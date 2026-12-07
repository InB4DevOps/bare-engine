// Single-token reference kernels for the native RadixArk text path. Operands
// in float workspaces have BF16-rounded values unless deliberately accumulated.
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math_constants.h>

static __device__ float rounded(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
static __device__ float fp4(unsigned char v) {
    return __half2float(__half(__nv_cvt_fp4_to_halfraw(v, __NV_E2M1)));
}
static __device__ float fp8(unsigned char v) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3)));
}
static __device__ float warp_sum(float x) {
    for (int delta = 16; delta; delta /= 2) x += __shfl_down_sync(0xffffffff, x, delta);
    return x;
}

extern "C" __global__ void q4_dense(int rows, int cols, const float *x,
                                     const __nv_bfloat16 *w, float *out) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float sum = 0;
    for (int i = lane; i < cols; i += 32)
        sum = fmaf(__bfloat162float(w[(size_t)row * cols + i]), x[i], sum);
    sum = warp_sum(sum);
    if (!lane) out[row] = rounded(sum);
}

static __device__ const __nv_bfloat16 *gdn_weight_row(int row,
        const __nv_bfloat16 *qkv, const __nv_bfloat16 *a,
        const __nv_bfloat16 *b, const __nv_bfloat16 *z) {
    constexpr int width = 2048;
    if (row < 8192) return qkv + row * width;
    if (row < 8224) return a + (row - 8192) * width;
    if (row < 8256) return b + (row - 8224) * width;
    return z + (row - 8256) * width;
}

// One warp computes the same projection row for up to four prompt tokens.
// Each lane uses q4_dense's FMA order; only the weight load is shared.
extern "C" __global__ void q4_gdn_projections(int tokens, const float *x,
        const __nv_bfloat16 *qkv, const __nv_bfloat16 *a, const __nv_bfloat16 *b,
        const __nv_bfloat16 *z, float *out) {
    constexpr int width = 2048, prepared = 8192 + 32 + 32;
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int first_token = blockIdx.y * 4;
    const __nv_bfloat16 *w = gdn_weight_row(row, qkv, a, b, z);
    float sums[4] = {};
    for (int i = lane; i < width; i += 32) {
        float weight = __bfloat162float(w[i]);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (first_token + t < tokens)
                sums[t] = fmaf(weight, x[(first_token+t)*width+i], sums[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (first_token + t < tokens) {
            float sum = warp_sum(sums[t]);
            if (!lane) {
                // Only [qkv, a, b] goes to the host. Retain the contiguous z
                // rows at the end of the buffer until the norm/gate kernel.
                int token = first_token + t;
                int dst = row < prepared ? token * prepared + row
                    : tokens * prepared + token * 4096 + row - prepared;
                out[dst] = rounded(sum);
            }
        }
    }
}

// Compute adjacent output channels per warp. Each element of an FMA
// pair belongs to a different token; its K stride, FMA chain, warp sum and
// BF16 rounding match the single-token projection.
static __device__ float hyper_down_silu(float, const float *);

template<int width, int panel, int channels = 4, bool activate = false>
static __device__ __forceinline__ void dense_panel(const float *x,
        const __nv_bfloat16 *weights, float *dst, int stride, const float *silu = nullptr) {
    int first_token = blockIdx.y * panel;
    int lane = threadIdx.x % 32;
    float2 sums[channels][panel / 2] = {};
    for (int i = lane; i < width; i += 32) {
        float2 w[channels];
        #pragma unroll
        for (int r = 0; r < channels; ++r) {
            float value = __bfloat162float(weights[r * width + i]);
            w[r] = make_float2(value, value);
        }
        #pragma unroll
        for (int t = 0; t < panel; t += 2) {
            const float *input = x + (first_token + t) * width + i;
            float2 pair = make_float2(input[0], input[width]);
            #pragma unroll
            for (int r = 0; r < channels; ++r)
                sums[r][t / 2] = __ffma2_rn(w[r], pair, sums[r][t / 2]);
        }
    }
    #pragma unroll
    for (int r = 0; r < channels; ++r) {
        #pragma unroll
        for (int t = 0; t < panel; t += 2) {
            float even = warp_sum(sums[r][t / 2].x);
            float odd = warp_sum(sums[r][t / 2].y);
            if (!lane) {
                even = rounded(even);
                odd = rounded(odd);
                if constexpr (activate) {
                    even = hyper_down_silu(even, silu);
                    odd = hyper_down_silu(odd, silu);
                }
                dst[(first_token + t) * stride + r] = even;
                dst[(first_token + t + 1) * stride + r] = odd;
            }
        }
    }
}

template<int panel>
static __device__ __forceinline__ void gdn_projection_panel(int tokens, const float *x,
        const __nv_bfloat16 *qkv, const __nv_bfloat16 *a, const __nv_bfloat16 *b,
        const __nv_bfloat16 *z, float *out) {
    constexpr int prepared = 8192 + 32 + 32;
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    // The four-channel panel cannot cross any projection boundary.
    const __nv_bfloat16 *weights = gdn_weight_row(row, qkv, a, b, z);
    float *dst = row < prepared ? out + row : out + tokens * prepared + row - prepared;
    dense_panel<2048,panel>(x, weights, dst, row < prepared ? prepared : 4096);
}

extern "C" __global__ void q4_gdn_projections16(int tokens, const float *x,
        const __nv_bfloat16 *qkv, const __nv_bfloat16 *a, const __nv_bfloat16 *b,
        const __nv_bfloat16 *z, float *out) {
    gdn_projection_panel<16>(tokens, x, qkv, a, b, z, out);
}

extern "C" __global__ void q4_gdn_token_panel_first(int tokens, const float *x,
        const __nv_bfloat16 *qkv, const __nv_bfloat16 *a, const __nv_bfloat16 *b,
        const __nv_bfloat16 *z, float *out) {
    constexpr int width = 2048, prepared = 8256, panel = 32, slice = 128;
    constexpr int channels = 4;
    const int tid = threadIdx.x, lane = tid % 32;
    const int row = (blockIdx.y * 8 + tid / 32) * channels;
    const int first = blockIdx.x * panel;
    const __nv_bfloat16 *w = gdn_weight_row(row, qkv, a, b, z);
    __shared__ float2 input_pairs[panel / 2][slice];
    float2 sums[channels][panel / 2] = {};
    for (int base = 0; base < width; base += slice) {
        for (int i = tid; i < (panel / 2) * slice; i += blockDim.x) {
            int pair = i / slice, k = i % slice;
            const float *p = x + (first + 2 * pair) * width + base + k;
            input_pairs[pair][k] = make_float2(p[0], p[width]);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < slice; k += 32) {
            float2 weight[channels];
            #pragma unroll
            for (int c = 0; c < channels; ++c) {
                float val = __bfloat162float(w[c * width + base + k + lane]);
                weight[c] = make_float2(val, val);
            }
            #pragma unroll
            for (int pair = 0; pair < panel / 2; ++pair) {
                float2 values = input_pairs[pair][k + lane];
                #pragma unroll
                for (int c = 0; c < channels; ++c)
                    sums[c][pair] = __ffma2_rn(weight[c], values, sums[c][pair]);
            }
        }
        __syncthreads();
    }
    float *dst = row < prepared ? out + row : out + tokens * prepared + row - prepared;
    const int stride = row < prepared ? prepared : 4096;
    #pragma unroll
    for (int c = 0; c < channels; ++c) {
        #pragma unroll
        for (int pair = 0; pair < panel / 2; ++pair) {
            float even = warp_sum(sums[c][pair].x);
            float odd = warp_sum(sums[c][pair].y);
            if (!lane) {
                dst[(first + 2 * pair) * stride + c] = rounded(even);
                dst[(first + 2 * pair + 1) * stride + c] = rounded(odd);
            }
        }
    }
}

extern "C" __global__ void q4_attention_out_proj8(const float *x,
        const __nv_bfloat16 *weight, float *out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    dense_panel<4096,8>(x, weight + row * 4096, out + row, 2048);
}

// The tile keeps normalization, mixing, gating and injection on the stream.
// Dot products preserve q4_dense's FP32 lane ordering and BF16 boundaries.
// Normalization reproduces the scalar fold of separately rounded squares, so
// each block stages one residual stream and folds its squares in index order.
static constexpr int H = 2048;
extern "C" __global__ void q4_hyper_norm(int tokens, const float *x,
        const __nv_bfloat16 *w, float *out) {
    __shared__ float products[H];
    __shared__ float inv;
    int stream = blockIdx.x;
    if (stream >= tokens * 4) return;
    const float *src = x + stream * H;
    w += (stream % 4) * H;
    out += stream * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = src[i];
        products[i] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        #pragma unroll 32
        for (int i = 0; i < H; ++i)
            sum = __fadd_rn(sum, products[i]);
        inv = 1.f / sqrtf(1e-6f + sum / H);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        out[i] = rounded(src[i] * inv * (1.f + __bfloat162float(w[i])));
}

// Share the down/up projection's weight row across four tokens. Each sum has
// the same lane-strided FMA chain and shuffle reduction as q4_dense.
template<int width>
static __device__ void hyper_dot4(int count, const float *x,
        const __nv_bfloat16 *weight, float (&sums)[4]) {
    int lane = threadIdx.x % 32;
    for (int i = lane; i < width; i += 32) {
        float w = __bfloat162float(weight[i]);
        #pragma unroll
        for (int t = 0; t < 4; ++t)
            if (t < count) sums[t] = fmaf(w, x[t * width + i], sums[t]);
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        if (t < count) sums[t] = rounded(warp_sum(sums[t]));
}

static __device__ float hyper_down_silu(float projection, const float *silu) {
    float scaled = projection * 0.25f;
    // Scaling can leave the BF16 grid only in the subnormal range.
    // There expf(-scaled) rounds to 1, so scalar SiLU is scaled/2.
    unsigned bits = __float_as_uint(scaled);
    return rounded((bits & 0xffff) ? scaled * 0.5f : silu[bits >> 16]);
}

extern "C" __global__ void q4_hyper_down_one(const float *x,
        const __nv_bfloat16 *w, const float *silu, float *out) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float sum = 0;
    #pragma unroll 32
    for (int i = lane; i < 4 * H; i += 32)
        sum = fmaf(__bfloat162float(w[row * 4 * H + i]), x[i], sum);
    float projection = rounded(warp_sum(sum));
    if (!lane) out[row] = hyper_down_silu(projection, silu);
}

extern "C" __global__ void q4_hyper_down(int tokens, const float *x,
        const __nv_bfloat16 *w, const float *silu, float *out) {
    int first = blockIdx.y * 4, row = blockIdx.x * 8 + threadIdx.x / 32;
    float sums[4] = {};
    hyper_dot4<4*H>(tokens - first, x + first * 4 * H, w + row * 4 * H, sums);
    for (int t = 0; t < 4 && first + t < tokens; ++t) {
        if (threadIdx.x % 32 == 0)
            out[(first + t) * 256 + row] = hyper_down_silu(sums[t], silu);
    }
}

// Verify at most four rows before inspecting predictions. Every logit uses the
// same FP32 lane-strided FMA/shuffle and BF16 boundary as q4_dense.
static constexpr int q4_vocab = 248320;
extern "C" __global__ void q4_verify_head(int tokens, const float *x,
        const __nv_bfloat16 *w, __nv_bfloat16 *logits) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    float sums[4] = {};
    hyper_dot4<H>(tokens, x, w + row * H, sums);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < tokens; ++t)
            logits[t * q4_vocab + row] = __float2bfloat16_rn(sums[t]);
}

extern "C" __global__ void q4_verify_ids(const __nv_bfloat16 *logits, unsigned *ids) {
    int t = blockIdx.x, lane = threadIdx.x;
    logits += t * q4_vocab;
    __shared__ float maxima[256];
    __shared__ unsigned indices[256];
    bool invalid = false;
    unsigned best = lane;
    float high = -CUDART_INF_F;
    for (int i = lane; i < q4_vocab; i += 256) {
        float score = __bfloat162float(logits[i]);
        invalid |= !isfinite(score);
        if (score > high) { high = score; best = i; }
    }
    maxima[lane] = high;
    indices[lane] = best;
    if (__syncthreads_or(invalid)) {
        if (!lane) ids[t] = ~0u;
        return;
    }
    for (int stride = 128; stride; stride /= 2) {
        if (lane < stride) {
            float other = maxima[lane + stride];
            unsigned index = indices[lane + stride];
            if (other > maxima[lane] || (other == maxima[lane] && index < indices[lane])) {
                maxima[lane] = other;
                indices[lane] = index;
            }
        }
        __syncthreads();
    }
    if (!lane) ids[t] = indices[0];
}

extern "C" __global__ void q4_hyper_mix8(const float *low,
        const __nv_bfloat16 *w, float *mix) {
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    dense_panel<256,8>(low, w + row * 256, mix + row, 4 * H);
}

extern "C" __global__ void q4_hyper_mix(int tokens, const float *low,
        const __nv_bfloat16 *w, float *mix) {
    int first = blockIdx.y * 4, row = blockIdx.x * 8 + threadIdx.x / 32;
    float sums[4] = {};
    hyper_dot4<256>(tokens - first, low + first * 256, w + row * 256, sums);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < 4 && first + t < tokens; ++t)
            mix[(first + t) * 8192 + row] = sums[t];
}

extern "C" __global__ void q4_hyper_gates(int tokens, const float *norm,
        const __nv_bfloat16 *w, const float *sigmoid_table, float *gates) {
    int token = blockIdx.x, row = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (token >= tokens || row >= 4) return;
    float sum = 0;
    for (int i = lane; i < 4 * H; i += 32)
        sum = fmaf(__bfloat162float(w[row * 4 * H + i]), norm[token * 4 * H + i], sum);
    sum = warp_sum(sum);
    if (!lane) {
        // Scalar gates are 2 * bf16(sigmoid(x * 0.25)); the host-built table
        // keeps the exp boundary identical.
        float scaled = rounded(sum) * 0.25f;
        gates[token * 4 + row] = 2 * rounded(sigmoid_table[__float_as_uint(scaled) >> 16]);
    }
}

// mixed[d] = bf16(sum_s bf16(bf16(sigmoid(mix)) * norm)) * 0.25, in scalar order.
extern "C" __global__ void q4_hyper_attention(int tokens, const float *mix,
        const float *norm, const float *sigmoid_table, float *attention) {
    int token = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens || i >= H) return;
    float value = -0.0f; // identity used by Rust's Iterator::sum::<f32>
    for (int s = 0; s < 4; ++s) {
        float gated = rounded(
            sigmoid_table[__float_as_uint(mix[token * 4 * H + s * H + i]) >> 16]);
        value += rounded(gated * norm[token * 4 * H + s * H + i]);
    }
    attention[token * H + i] = rounded(value * 0.25f);
}

// updated = bf16(residual + bf16(gate * mixed)) per residual stream.
extern "C" __global__ void q4_hyper_inject(int tokens, const float *residuals,
        const float *attention, const float *gates, float *updated) {
    int token = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens || i >= H) return;
    float mixed = attention[token * H + i];
    for (int h = 0; h < 4; ++h) {
        float residual = residuals[token * 4 * H + h * H + i];
        updated[token * 4 * H + h * H + i] =
            rounded(residual + rounded(gates[token * 4 + h] * mixed));
    }
}

static __device__ void quantize_row(int cols, const float *x, float global_scale, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    float mx = fabsf(x[i]);
    unsigned mask = __activemask();
    for (int step = 8; step; step /= 2) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, step, 16));
    float scale = global_scale * fp8(__nv_cvt_float_to_fp8(mx / (6.0f * global_scale), __NV_SATFINITE, __NV_E4M3));
    out[i] = scale == 0 ? 0 : scale * fp4(__nv_cvt_float_to_fp4(x[i] / scale, __NV_E2M1, cudaRoundNearest));
}

extern "C" __global__ void q4_quantize(int cols, const float *x, float global_scale, float *out) {
    quantize_row(cols, x, global_scale, out);
}

static __device__ void expert_dot(int rows, int cols, const float *x, const unsigned char *w,
                                   const unsigned char *scales, float global_scale, float *out) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float sum = 0;
    for (int i = lane; i < cols / 2; i += 32) {
        unsigned char pair = w[(size_t)row * (cols / 2) + i];
        float s = fp8(scales[(size_t)row * (cols / 16) + i / 8]);
        sum += s * (x[2*i] * fp4(pair & 15) + x[2*i+1] * fp4(pair >> 4));
    }
    sum = warp_sum(sum);
    if (!lane) out[row] = rounded(sum * global_scale);
}

extern "C" __global__ void q4_expert(int rows, int cols, const float *x, const unsigned char *w,
                                      const unsigned char *scales, float global_scale, float *out) {
    expert_dot(rows, cols, x, w, scales, global_scale, out);
}

// The layer's immutable descriptors are in expert-major, gate/up/down order.
struct Projection {
    const unsigned char *weight, *scales;
    float input_scale, weight_scale;
};
static_assert(sizeof(Projection) == 24);

// Four tokens share each dense weight row; hyper_dot4 preserves q4_dense's
// per-lane FMA chain, warp reduction and BF16 rounding.
extern "C" __global__ void q4_moe_inputs(int tokens, const float *x,
        const __nv_bfloat16 *gate, const __nv_bfloat16 *up,
        const __nv_bfloat16 *router, const __nv_bfloat16 *shared_gate,
        const float *sigmoid, float *gate_up, unsigned short *logits, float *gates) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, first = blockIdx.y * 4;
    if (row > 1280) return;
    const __nv_bfloat16 *w;
    if (row < 512) w = gate + row * H;
    else if (row < 1024) w = up + (row - 512) * H;
    else if (row < 1280) w = router + (row - 1024) * H;
    else w = shared_gate;
    float sums[4] = {};
    hyper_dot4<H>(tokens - first, x + first * H, w, sums);
    if (threadIdx.x % 32 == 0) {
        for (int t = 0; t < 4 && first + t < tokens; ++t) {
            int token = first + t;
            if (row < 1024) gate_up[token * 1024 + row] = sums[t];
            else if (row < 1280) logits[token * 256 + row - 1024] = __float_as_uint(sums[t]) >> 16;
            else gates[token] = rounded(sigmoid[__float_as_uint(sums[t]) >> 16]);
        }
    }
}

extern "C" __global__ void q4_moe_shared_down(int tokens, const float *activated,
        const __nv_bfloat16 *w, const float *gates, float *shared) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, first = blockIdx.y * 4;
    float sums[4] = {};
    hyper_dot4<512>(tokens - first, activated + first * 512, w + row * 512, sums);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < 4 && first + t < tokens; ++t)
            shared[(first + t) * H + row] = rounded(gates[first + t] * sums[t]);
}

template<int width>
static __device__ void shared_moe_dot16(const float *x, const __nv_bfloat16 *weight,
        float (&sums)[16]) {
    const int lane = threadIdx.x % 32;
    for (int i = lane; i < width; i += 32) {
        const float w = __bfloat162float(weight[i]);
        #pragma unroll
        for (int token = 0; token < 16; ++token)
            sums[token] = fmaf(w, x[token * width + i], sums[token]);
    }
    #pragma unroll
    for (int token = 0; token < 16; ++token)
        sums[token] = rounded(warp_sum(sums[token]));
}

extern "C" __global__ void q4_moe_inputs16(int tokens, const float *x,
        const __nv_bfloat16 *gate, const __nv_bfloat16 *up,
        const __nv_bfloat16 *router, const __nv_bfloat16 *shared_gate,
        const float *sigmoid, float *gate_up, unsigned short *logits, float *gates) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, first = blockIdx.y * 16;
    if (row > 1280) return;
    const __nv_bfloat16 *w;
    if (row < 512) w = gate + row * H;
    else if (row < 1024) w = up + (row - 512) * H;
    else if (row < 1280) w = router + (row - 1024) * H;
    else w = shared_gate;
    float sums[16] = {};
    shared_moe_dot16<H>(x + first * H, w, sums);
    if (threadIdx.x % 32 == 0) {
        for (int t = 0; t < 16; ++t) {
            int token = first + t;
            if (row < 1024) gate_up[token * 1024 + row] = sums[t];
            else if (row < 1280) logits[token * 256 + row - 1024] = __float_as_uint(sums[t]) >> 16;
            else gates[token] = rounded(sigmoid[__float_as_uint(sums[t]) >> 16]);
        }
    }
}

extern "C" __global__ void q4_moe_shared_down16(int tokens, const float *activated,
        const __nv_bfloat16 *w, const float *gates, float *shared) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, first = blockIdx.y * 16;
    float sums[16] = {};
    shared_moe_dot16<512>(activated + first * 512, w + row * 512, sums);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < 16; ++t)
            shared[(first + t) * H + row] = rounded(gates[first + t] * sums[t]);
}

// A route packs the BF16 weight in the high half and the expert ID in the low half.
static __device__ int projection_index(int down, int job, const unsigned *routes) {
    int expert = routes[down ? job : job / 2] & 0xffff;
    return 3 * expert + (down ? 2 : job % 2);
}

extern "C" __global__ void q4_batch_quantize(int down, const Projection *projections, const unsigned *routes,
                                              const float *x, float *out) {
    int job = blockIdx.y;
    int cols = down ? 512 : 2048;
    int index = projection_index(down, job, routes);
    int src = down ? job : job/16;
    quantize_row(cols, x + src*cols, projections[index].input_scale, out + job*cols);
}

template<int width>
struct ExpertPanel {
    unsigned short expert, count, slots[width];
};
static_assert(sizeof(ExpertPanel<2>) == 8 && sizeof(ExpertPanel<4>) == 12);

// Each lane owns the same sequence of pairs as expert_dot, but unpacks the
// weights and scale once for several independent slots. Keep the high-nibble
// product rounded before the low-nibble FMA, as in the scalar GB10 kernel.
template<int width, int cols, int rows, bool down>
static __device__ void expert_panel_dot(const Projection *projections,
        const ExpertPanel<width> &panel, const float *x, float *out) {
    int proj = down ? 2 : blockIdx.z;
    Projection p = projections[3 * panel.expert + proj];
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int jobs[width];
    float sums[width] = {};
    #pragma unroll
    for (int t = 0; t < width; ++t)
        jobs[t] = down ? panel.slots[t] : panel.slots[t] * 2 + proj;
    const unsigned char *weights = p.weight + row * (cols / 2);
    const unsigned char *scales = p.scales + row * (cols / 16);
    int count = panel.count;
    #pragma unroll 2
    for (int i = lane; i < cols / 2; i += 32) {
        float2 w = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(weights[i], __NV_E2M1)));
        float s = fp8(scales[i / 8]);
        #pragma unroll
        for (int t = 0; t < width; ++t) {
            if (t < count) {
                float2 a = reinterpret_cast<const float2 *>(x + jobs[t] * cols)[i];
                sums[t] = fmaf(s, fmaf(a.x, w.x, __fmul_rn(a.y, w.y)), sums[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < width; ++t) {
        if (t < count) {
            float sum = warp_sum(sums[t]);
            if (!lane) out[jobs[t] * rows + row] = rounded(sum * p.weight_scale);
        }
    }
}

template<int width>
static __device__ void batch_expert(int down, const Projection *p,
        const ExpertPanel<width> &panel, const float *x, float *out) {
    if (down) expert_panel_dot<width, 512, 2048, true>(p, panel, x, out);
    else expert_panel_dot<width, 2048, 512, false>(p, panel, x, out);
}

extern "C" __global__ void q4_batch_expert(int down, const Projection *p, const unsigned *routes,
                                            const float *x, float *out) {
    int slot = blockIdx.y;
    ExpertPanel<1> panel = {static_cast<unsigned short>(routes[slot]), 1,
                            {static_cast<unsigned short>(slot)}};
    batch_expert(down, p, panel, x, out);
}

extern "C" __global__ void q4_batch_expert2(int down, const Projection *p,
        const ExpertPanel<2> *panels, const float *x, float *out) {
    batch_expert(down, p, panels[blockIdx.y], x, out);
}

extern "C" __global__ void q4_batch_expert4(int down, const Projection *p,
        const ExpertPanel<4> *panels, const float *x, float *out) {
    batch_expert(down, p, panels[blockIdx.y], x, out);
}

extern "C" __global__ void q4_batch_swiglu(const float *gate_up, const float *silu, float *activated) {
    int job = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float g = gate_up[job*1024+d], u = gate_up[job*1024+512+d];
    activated[job*512+d] = rounded(silu[__float_as_uint(g) >> 16] * u);
}

extern "C" __global__ void q4_batch_reduce(const float *experts, const unsigned *routes,
                                            const float *shared, float *out) {
    int token = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    // Keep both roundings and the scalar router's slot order.
    for (int i = token * 8; i < (token + 1) * 8; ++i) {
        float weight = __uint_as_float(routes[i] & 0xffff0000);
        sum = __fadd_rn(sum, __fmul_rn(weight, experts[i*2048+d]));
    }
    out[token*2048+d] = rounded(rounded(sum) + shared[token*2048+d]);
}

// Each warp maintains one value channel of a 128-wide Gated DeltaNet state.
// x contains normalized/scaled q, normalized k, v, decay and beta, in order.
extern "C" __global__ void q4_recurrent(const float *x, float *state, float *out) {
    int channel = blockIdx.x * 8 + threadIdx.x / 32;
    int lane = threadIdx.x % 32, head = channel / 128, key_head = head / 2;
    const float *q = x + 128 * key_head, *k = q + 2048;
    float *row = state + channel * 128;
    float decay = x[8192 + head], beta = x[8192 + 32 + head];
    float prev[4], projected = 0;
    for (int j = 0; j < 4; ++j) {
        int d = 32*j + lane;
        prev[j] = row[d] * decay;
        projected = fmaf(prev[j], k[d], projected);
    }
    float delta = (x[4096+channel] - __shfl_sync(0xffffffff, warp_sum(projected), 0)) * beta;
    float result = 0;
    for (int j = 0; j < 4; ++j) {
        int d = 32*j + lane;
        row[d] = fmaf(k[d], delta, prev[j]);
        result = fmaf(row[d], q[d], result);
    }
    result = warp_sum(result);
    if (!lane) out[channel] = rounded(result);
}

// A warp owns the same state row as in q4_recurrent for the whole tile.
// Each lane's four FP32 values stay in registers between causal positions.
extern "C" __global__ void q4_recurrent_tile(int tokens, const float *x,
                                              float *state, float *out) {
    int channel = blockIdx.x * 8 + threadIdx.x / 32;
    int lane = threadIdx.x % 32, head = channel / 128, key_head = head / 2;
    float *row = state + channel * 128;
    float values[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) values[j] = row[j * 32 + lane];
    for (int t = 0; t < tokens; ++t) {
        const float *input = x + t * (8192 + 64);
        const float *q = input + 128 * key_head, *k = q + 2048;
        float projected = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] *= input[8192 + head];
            projected = fmaf(values[j], k[32 * j + lane], projected);
        }
        float previous = __shfl_sync(0xffffffff, warp_sum(projected), 0);
        float delta = (input[4096 + channel] - previous) * input[8192 + 32 + head];
        float result = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = 32 * j + lane;
            values[j] = fmaf(k[d], delta, values[j]);
            result = fmaf(values[j], q[d], result);
        }
        result = warp_sum(result);
        if (!lane) out[t * 4096 + channel] = rounded(result);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) row[j * 32 + lane] = values[j];
}

// One block normalizes a complete value head. The 128 separately rounded
// squares must be folded in index order (not a tree), just like ops::norm.
// Each QSA head stores its 256 gates immediately after its query.
extern "C" __global__ void q4_qsa_gate(float *values, const float *projections,
                                        const float *sigmoid) {
    int token = blockIdx.y, head = blockIdx.x, d = threadIdx.x;
    int i = token * 4096 + head * 256 + d;
    float g = projections[token * 9856 + head * 512 + 256 + d];
    values[i] = rounded(__fmul_rn(values[i], rounded(sigmoid[__float_as_uint(g) >> 16])));
}

extern "C" __global__ void q4_gdn_gate(float *y, const float *z,
                                        const __nv_bfloat16 *w, const float *sigmoid) {
    __shared__ float squares[128], inv;
    int d = threadIdx.x, i = blockIdx.x * 128 + d;
    float v = y[i];
    squares[d] = __fmul_rn(v, v);
    __syncthreads();
    if (!d) {
        float sum = -0.f;
        for (int j = 0; j < 128; ++j) sum = __fadd_rn(sum, squares[j]);
        inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(1e-6f, __fmul_rn(sum, 1.f / 128))));
    }
    __syncthreads();
    // Include the +0 weight offset, even for -0 weights. Round to BF16
    // before applying the host-computed sigmoid of the BF16 z projection.
    float weight = __fadd_rn(0.f, __bfloat162float(w[d]));
    float normalized = rounded(__fmul_rn(__fmul_rn(v, inv), weight));
    y[i] = rounded(__fmul_rn(normalized, sigmoid[__float_as_uint(z[i]) >> 16]));
}

extern "C" __global__ void q4_gdn_out_proj(int tokens, const float *x,
                                            const __nv_bfloat16 *w, float *out) {
    int first = blockIdx.y * 4, row = blockIdx.x * 8 + threadIdx.x / 32;
    float sums[4] = {};
    hyper_dot4<4096>(tokens - first, x + first * 4096, w + row * 4096, sums);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < 4 && first + t < tokens; ++t)
            out[(first + t) * 2048 + row] = sums[t];
}

static __device__ const __nv_bfloat16 *qsa_weight_row(int row,
        const __nv_bfloat16 *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v,
        const __nv_bfloat16 *index) {
    if (row < 8192) return q + row * H;
    if (row < 8704) return k + (row - 8192) * H;
    if (row < 9216) return v + (row - 8704) * H;
    return index + (row - 9216) * H;
}

extern "C" __global__ void q4_qsa_projections(int tokens, const float *x,
        const __nv_bfloat16 *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v,
        const __nv_bfloat16 *index, float *out) {
    constexpr int stride = 8192 + 512 + 512 + 640;
    int row = blockIdx.x * 8 + threadIdx.x / 32, first = blockIdx.y * 4;
    const __nv_bfloat16 *w = qsa_weight_row(row, q, k, v, index);
    float sums[4] = {};
    hyper_dot4<H>(tokens - first, x + first * H, w, sums);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < 4 && first + t < tokens; ++t)
            out[(first + t) * stride + row] = sums[t];
}

extern "C" __global__ void q4_qsa_projections_packed(int panel, const float *x,
        const __nv_bfloat16 *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v,
        const __nv_bfloat16 *index, float *out) {
    constexpr int stride = 8192 + 512 + 512 + 640;
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * (panel == 32 ? 2 : 4);
    const __nv_bfloat16 *w = qsa_weight_row(row, q, k, v, index);
    if (panel == 32) dense_panel<H,32,2>(x, w, out + row, stride);
    else if (panel == 16) dense_panel<H,16>(x, w, out + row, stride);
    else dense_panel<H,8>(x, w, out + row, stride);
}

extern "C" __global__ void q4_ple_projections(int tokens, const float *x,
        const __nv_bfloat16 *key, const __nv_bfloat16 *value, float *out) {
    constexpr int stride = 5 * H;
    int row = blockIdx.x * 8 + threadIdx.x / 32, first = blockIdx.y * 4;
    const __nv_bfloat16 *w = row < 4 * H ? key + row * H : value + (row - 4 * H) * H;
    float sums[4] = {};
    hyper_dot4<H>(tokens - first, x + first * H, w, sums);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < 4 && first + t < tokens; ++t)
            out[(first + t) * stride + row] = sums[t];
}

// The indexer is *not* an attention dot product: ad49b2f sums separately
// rounded products serially, applies ReLU per head, then sums heads in order.
extern "C" __global__ void q4_qsa_scores(int groups, int tail, const float *q,
        const unsigned short *keys, float *scores) {
    int token = blockIdx.y;
    scores += token * (groups + (tail + gridDim.y - 1) / 4);
    groups += (tail + token) / 4;
    q += token * 512;
    __shared__ float tile[8][129]; // pad to avoid bank conflicts across groups
    __shared__ float heads[8][4];
    int t = threadIdx.x, first = blockIdx.x * 8;
    for (int i = t; i < 8 * 128; i += blockDim.x) {
        if (first + i / 128 < groups)
            tile[i / 128][i % 128] = __uint_as_float((unsigned)keys[first * 128 + i] << 16);
    }
    __syncthreads();
    if (t >= 32) return;
    int g = t / 4, h = t % 4;
    if (first + g < groups) {
        float dot = -0.f;
        for (int d = 0; d < 128; ++d)
            dot = __fadd_rn(dot, __fmul_rn(q[h * 128 + d], tile[g][d]));
        heads[g][h] = fmaxf(dot, 0.f);
    }
    __syncwarp();
    if (h == 0 && first + g < groups) {
        float sum = -0.f;
        for (int j = 0; j < 4; ++j) sum = __fadd_rn(sum, heads[g][j]);
        scores[first + g] = sum;
    }
}


// One warp per query, one lane per key group. Eight queries share each key load.
extern "C" __global__ void q4_qsa_scores8(int groups, int tail, const float *queries,
        const unsigned short *keys, float *scores) {
    constexpr int width = 128, heads = 4;
    __shared__ float keys_by_dim[width][33];
    __shared__ float queries_by_token[8][heads][width];
    int tid = threadIdx.x, first = blockIdx.x * 32, first_token = blockIdx.y * 8;
    int tokens = gridDim.y * 8, stride = groups + (tail + tokens - 1) / 4;
    for (int i = tid; i < 32 * width; i += blockDim.x) {
        int group = first + i / width;
        if (group < stride)
            keys_by_dim[i % width][i / width] = __uint_as_float((unsigned)keys[group * width + i % width] << 16);
        queries_by_token[i / 512][(i / width) % heads][i % width] =
            queries[first_token * 512 + i];
    }
    __syncthreads();
    int warp = tid / 32, lane = tid % 32, group = first + lane;
    int token = first_token + warp;
    if (group >= groups + (tail + token) / 4) return;
    float dot[heads] = {-0.f, -0.f, -0.f, -0.f};
    #pragma unroll 4
    for (int d = 0; d < width; ++d) {
        float key = keys_by_dim[d][lane];
        #pragma unroll
        for (int h = 0; h < heads; ++h)
            dot[h] = __fadd_rn(dot[h], __fmul_rn(queries_by_token[warp][h][d], key));
    }
    float sum = -0.f;
    #pragma unroll
    for (int h = 0; h < heads; ++h) sum = __fadd_rn(sum, fmaxf(dot[h], 0.f));
    scores[token * stride + group] = sum;
}

// Monotonic unsigned key for Rust f32::total_cmp (including signed zero).
static __device__ unsigned qsa_order(float value) {
    unsigned bits = __float_as_uint(value);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

extern "C" __global__ void q4_qsa_positions(int groups, int tail, const float *scores, int *ids) {
    int token = blockIdx.y;
    scores += token * (groups + (tail + gridDim.y - 1) / 4);
    groups += (tail + token) / 4;
    tail = (tail + token) % 4;
    ids += token * 2052; // int4-aligned even when the previous row has a tail
    __shared__ int histogram[256], remaining;
    __shared__ unsigned cutoff;
    int t = threadIdx.x;
    if (!t) { cutoff = 0; remaining = 512; }
    // Find the 512th score's total-order key one byte at a time. `remaining`
    // is then the number to keep among groups tied at exactly that score.
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) histogram[t] = 0;
        __syncthreads();
        unsigned prefix = cutoff;
        for (int i = t; i < groups; i += blockDim.x) {
            unsigned bits = qsa_order(scores[i]);
            if ((bits & mask) == prefix) atomicAdd(histogram + ((bits >> shift) & 255), 1);
        }
        __syncthreads();
        if (!t) {
            for (int digit = 255; digit >= 0; --digit) {
                if (remaining <= histogram[digit]) {
                    cutoff |= (unsigned)digit << shift;
                    break;
                }
                remaining -= histogram[digit];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    // Compact an entire block in chronological order. Each warp contributes
    // counts of (strictly above cutoff, tied); the pair fits in two 16-bit
    // fields even after summing all 1024 lanes.
    __shared__ unsigned warp_counts[32];
    int warp = t / 32, lane = t % 32, warps = blockDim.x / 32;
    int equal_budget = remaining, written = 0;
    unsigned earlier = (1u << lane) - 1;
    for (int first = 0; first < groups && written < 512; first += blockDim.x) {
        int group = first + t;
        unsigned key = group < groups ? qsa_order(scores[group]) : 0;
        unsigned equal = __ballot_sync(~0u, group < groups && key == cutoff);
        unsigned above = __ballot_sync(~0u, group < groups && key > cutoff);
        if (!lane) warp_counts[warp] = (__popc(above) << 16) | __popc(equal);
        __syncthreads();
        unsigned sum = lane < warps ? warp_counts[lane] : 0;
        for (int step = 1; step < warps; step *= 2) {
            unsigned prev = __shfl_up_sync(~0u, sum, step);
            if (lane >= step) sum += prev;
        }
        unsigned prefix = __shfl_sync(~0u, sum, max(0, warp - 1));
        if (!warp) prefix = 0;
        unsigned total = __shfl_sync(~0u, sum, warps - 1);
        int before_above = (prefix >> 16) + __popc(above & earlier);
        int before_equal = (prefix & 65535) + __popc(equal & earlier);
        if (group < groups && (key > cutoff || (key == cutoff && before_equal < equal_budget))) {
            int index = written + before_above + min(before_equal, equal_budget);
            int base = group * 4;
            reinterpret_cast<int4 *>(ids)[index] =
                make_int4(base, base + 1, base + 2, base + 3);
        }
        int kept_equal = min(equal_budget, int(total & 65535));
        written += (total >> 16) + kept_equal;
        equal_budget -= kept_equal;
        __syncthreads();
    }
    if (t < tail) ids[2048 + t] = groups * 4 + t;
}

static __device__ int qsa_visible(int pos) {
    return min((pos + 1) / 4, 512) * 4 + (pos + 1) % 4;
}

// In a tile `stride` bounds every row; `n` is that row's own causal count.
// Dense rows address the prefix directly. Sparse rows address the selector IDs.
static __device__ const int *qsa_row_ids(int pos, const int *ids) {
    return pos < 2051 ? nullptr : ids + blockIdx.y * 2052;
}

extern "C" __global__ void q4_scores(int stride, const int *ids, const float *q,
                                      const __nv_bfloat16 *keys, float *scores, int start) {
    int n = stride;
    if (start >= 0) {
        int pos = start + blockIdx.y;
        n = qsa_visible(pos);
        ids = qsa_row_ids(pos, ids);
        q += blockIdx.y * 4096;
        scores += blockIdx.y * 16 * stride;
    }
    int entry = blockIdx.x * 8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (entry >= 16*n) return;
    int head = entry/n;
    size_t off = (size_t)(ids ? ids[entry % n] : entry % n)*512 + (head/8)*256;
    float dot = 0;
    for (int d = lane; d < 256; d += 32) dot = fmaf(q[head*256+d], __bfloat162float(keys[off+d]), dot);
    dot = warp_sum(dot);
    if (!lane) scores[entry] = dot / 16.0f;
}

// A KV head serves eight query heads. A warp reuses one selected key while
// preserving the scalar scorer's eight lane-strided FMAs and final warp sum
// separately for every query head.
extern "C" __global__ void q4_qsa_head_scores(int stride, const int *ids, const float *q,
        const __nv_bfloat16 *keys, float *scores, int start) {
    int pos = start + blockIdx.y, n = qsa_visible(pos);
    int entry = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (entry >= n) return;
    ids = qsa_row_ids(pos, ids);
    int key_pos = ids ? ids[entry] : entry;
    int kv_head = blockIdx.z;
    keys += key_pos * 512 + kv_head * 256;
    q += blockIdx.y * 4096 + kv_head * 8 * 256;
    scores += blockIdx.y * 16 * stride + kv_head * 8 * n + entry;
    float2 sums[4] = {};
    #pragma unroll
    for (int d = lane; d < 256; d += 32) {
        float key = __bfloat162float(keys[d]);
        #pragma unroll
        for (int h = 0; h < 8; h += 2) {
            float2 query = make_float2(q[h * 256 + d], q[(h + 1) * 256 + d]);
            sums[h / 2] = __ffma2_rn(query, make_float2(key, key), sums[h / 2]);
        }
    }
    #pragma unroll
    for (int h = 0; h < 8; h += 2) {
        float even = warp_sum(sums[h / 2].x), odd = warp_sum(sums[h / 2].y);
        if (!lane) {
            scores[h * n] = even / 16.f;
            scores[(h + 1) * n] = odd / 16.f;
        }
    }
}

extern "C" __global__ void q4_softmax(int stride, float *scores, int start) {
    int n = stride;
    if (start >= 0) {
        n = qsa_visible(start + blockIdx.y);
        scores += blockIdx.y * 16 * stride;
    }
    int d = threadIdx.x;
    float *row = scores + blockIdx.x*n;
    __shared__ float sm[256];
    float mx = -INFINITY;
    for (int i = d; i < n; i += 256) mx = fmaxf(mx,row[i]);
    sm[d] = mx; __syncthreads();
    for (int step=128; step; step/=2) {
        if (d < step) sm[d] = fmaxf(sm[d],sm[d+step]);
        __syncthreads();
    }
    mx = sm[0]; __syncthreads();
    float sum = 0;
    for (int i=d; i<n; i+=256) { row[i] = expf(row[i]-mx); sum += row[i]; }
    sm[d] = sum; __syncthreads();
    for (int step=128; step; step/=2) {
        if (d < step) sm[d] += sm[d+step];
        __syncthreads();
    }
    for (int i=d; i<n; i+=256) row[i] /= sm[0];
}

extern "C" __global__ void q4_values(int stride, const int *ids, const float *scores,
                                      const __nv_bfloat16 *values, float *out, int start) {
    int n = stride;
    if (start >= 0) {
        int pos = start + blockIdx.y;
        n = qsa_visible(pos);
        ids = qsa_row_ids(pos, ids);
        scores += blockIdx.y * 16 * stride;
        out += blockIdx.y * 4096;
    }
    int head = blockIdx.x, d = threadIdx.x;
    float v = 0;
    for (int i=0; i<n; ++i) {
        size_t off = (size_t)(ids ? ids[i] : i)*512 + (head/8)*256 + d;
        v = fmaf(scores[head*n+i], __bfloat162float(values[off]), v);
    }
    out[head*256+d] = rounded(v);
}

// Give independent channel ranges to different blocks, and issue several
// independent V loads ahead of the serial, increasing-ID FMA chain.
template<int batch, typename Index>
static __device__ void qsa_gather_values(int n, int d, int kv_head, const int *ids,
        const float *weights, const __nv_bfloat16 *values, float *out) {
    float sum = 0.f;
    int i = 0;
    for (; i + batch <= n; i += batch) {
        float gathered[batch];
        #pragma unroll
        for (int j = 0; j < batch; ++j) {
            int pos = ids ? ids[i + j] : i + j;
            gathered[j] = __bfloat162float(values[Index(pos) * 512 + kv_head * 256 + d]);
        }
        #pragma unroll
        for (int j = 0; j < batch; ++j)
            sum = fmaf(weights[i + j], gathered[j], sum);
    }
    for (; i < n; ++i) {
        int pos = ids ? ids[i] : i;
        sum = fmaf(weights[i], __bfloat162float(values[Index(pos) * 512 + kv_head * 256 + d]), sum);
    }
    out[d] = rounded(sum);
}

extern "C" __global__ void q4_qsa_values(int stride, const int *ids, const float *scores,
        const __nv_bfloat16 *values, float *out, int start) {
    int token = blockIdx.y, pos = start + token, n = qsa_visible(pos);
    int chunks = 256 / blockDim.x, head = blockIdx.x / chunks;
    int d = (blockIdx.x % chunks) * blockDim.x + threadIdx.x;
    ids = qsa_row_ids(pos, ids);
    scores += token * 16 * stride + head * n;
    out += token * 4096 + head * 256;
    // At most 2^20 positions x 512 elements: the single-row-dominated
    // 32-channel launch can form each gather offset in a single i32.
    if (blockDim.x == 32)
        qsa_gather_values<8, int>(n, d, head / 8, ids, scores, values, out);
    else
        qsa_gather_values<16, size_t>(n, d, head / 8, ids, scores, values, out);
}

// Adjacent query heads share one KV head. Both packed FP32 lanes accumulate
// every selected position in its original order, then round independently.
extern "C" __global__ void q4_qsa_paired_values(int start,int stride,const int *ids,const float *scores,
                          const __nv_bfloat16 *values,float *out) {
    constexpr int batch = 16;
    int token=blockIdx.y,pos=start+token,n=qsa_visible(pos);
    ids=qsa_row_ids(pos,ids);
    int chunks=256/blockDim.x, head=2*(blockIdx.x/chunks);
    int channel=(blockIdx.x%chunks)*blockDim.x+threadIdx.x;
    values+=head/8*256+channel;
    scores+=token*16*stride+head*n;
    float2 sum={};
    int i=0;
    for(;i+batch<=n;i+=batch) {
        float gathered[batch];
        #pragma unroll
        for(int j=0;j<batch;++j) gathered[j]=__bfloat162float(values[(ids?ids[i+j]:i+j)*512]);
        #pragma unroll
        for(int j=0;j<batch;++j) {
            float2 w=make_float2(scores[i+j],scores[n+i+j]);
            sum=__ffma2_rn(w,make_float2(gathered[j],gathered[j]),sum);
        }
    }
    for(;i<n;++i) {
        float v=__bfloat162float(values[(ids?ids[i]:i)*512]);
        sum=__ffma2_rn(make_float2(scores[i],scores[n+i]),make_float2(v,v),sum);
    }
    out+=token*4096+head*256+channel;
    out[0]=rounded(sum.x);out[256]=rounded(sum.y);
}
// One warp computes R output channels for the same set of routed slots.
// Retain the scalar kernel's K positions, operation order and output rounding.
template<int R, int N, int K, int M, bool Down, bool TokenInput = false, int W>
__device__ void expert_rows(const Projection *desc, const ExpertPanel<W> &panel,
                            const float *input, float *out) {
    const int proj = Down ? 2 : blockIdx.z;
    const Projection p = desc[3 * panel.expert + proj];
    const int row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    const int lane = threadIdx.x % 32;
    int jobs[N];
    float2 sums[R][(N + 1) / 2] = {};
    #pragma unroll
    for (int t = 0; t < N; ++t)
        jobs[t] = Down ? panel.slots[t] : panel.slots[t] * 2 + proj;
    #pragma unroll 2
    for (int i = lane; i < K / 2; i += 32) {
        float2 a[N];
        #pragma unroll
        for (int t = 0; t < N; ++t)
            a[t] = reinterpret_cast<const float2 *>(input + (TokenInput ? panel.slots[t] / 8 : jobs[t]) * K)[i];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            unsigned char byte = p.weight[(row + r) * (K / 2) + i];
            float2 w = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1)));
            float scale = fp8(p.scales[(row + r) * (K / 16) + i / 8]);
            // Pair independent routed tokens, preserving each lane's
            // rounded product, dot FMA, and scaled accumulation FMA.
            #pragma unroll
            for (int t = 0; t + 1 < N; t += 2) {
                float2 lo = make_float2(a[t].x, a[t + 1].x);
                float2 hi = make_float2(a[t].y, a[t + 1].y);
                float2 prod = __fmul2_rn(hi, make_float2(w.y, w.y));
                float2 dot = __ffma2_rn(lo, make_float2(w.x, w.x), prod);
                sums[r][t / 2] = __ffma2_rn(make_float2(scale, scale), dot, sums[r][t / 2]);
            }
            if constexpr (N % 2) {
                float dot = fmaf(a[N - 1].x, w.x, __fmul_rn(a[N - 1].y, w.y));
                sums[r][N / 2].x = fmaf(scale, dot, sums[r][N / 2].x);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            float v = warp_sum(t % 2 ? sums[r][t / 2].y : sums[r][t / 2].x);
            if (!lane) out[jobs[t] * M + row + r] = rounded(v * p.weight_scale);
        }
    }
}

template<int R, int K, int M, bool Down>
static __device__ void expert_rows_kernel(const Projection *desc, const ExpertPanel<4> *panels,
                                   const float *input, float *out) {
    const auto &panel = panels[blockIdx.y];
    switch (panel.count) {
        case 1: expert_rows<R,1,K,M,Down>(desc,panel,input,out); break;
        case 2: expert_rows<R,2,K,M,Down>(desc,panel,input,out); break;
        case 3: expert_rows<R,3,K,M,Down>(desc,panel,input,out); break;
        case 4: expert_rows<R,4,K,M,Down>(desc,panel,input,out); break;
    }
}

extern "C" __global__ void q4_expert_prefill_gate_up(const Projection *desc, const ExpertPanel<4> *panels, const float *input, float *out) {
    expert_rows_kernel<4,2048,512,false>(desc,panels,input,out);
}
extern "C" __global__ void q4_expert_prefill_down(const Projection *desc, const ExpertPanel<4> *panels, const float *input, float *out) {
    expert_rows_kernel<4,512,2048,true>(desc,panels,input,out);
}

__device__ __constant__ unsigned long long exp_scale_bits[32] = {0x3ff0000000000000ULL,0x3fefd9b0d3158574ULL,0x3fefb5586cf9890fULL,0x3fef9301d0125b51ULL,0x3fef72b83c7d517bULL,0x3fef54873168b9aaULL,0x3fef387a6e756238ULL,0x3fef1e9df51fdee1ULL,0x3fef06fe0a31b715ULL,0x3feef1a7373aa9cbULL,0x3feedea64c123422ULL,0x3feece086061892dULL,0x3feebfdad5362a27ULL,0x3feeb42b569d4f82ULL,0x3feeab07dd485429ULL,0x3feea47eb03a5585ULL,0x3feea09e667f3bcdULL,0x3fee9f75e8ec5f74ULL,0x3feea11473eb0187ULL,0x3feea589994cce13ULL,0x3feeace5422aa0dbULL,0x3feeb737b0cdc5e5ULL,0x3feec49182a3f090ULL,0x3feed503b23e255dULL,0x3feee89f995ad3adULL,0x3feeff76f2fb5e47ULL,0x3fef199bdd85529cULL,0x3fef3720dcef9069ULL,0x3fef5818dcfba487ULL,0x3fef7c97337b9b5fULL,0x3fefa4afa2a490daULL,0x3fefd0765b6e4540ULL};
__device__ float host_expf(float v) {
    if (isnan(v)) return v + v;
    if (v > __uint_as_float(0x42b17217)) return __uint_as_float(0x7f800000);
    if (v < __uint_as_float(0xc2cff1b4)) return 0.f;
    double z = __dmul_rn(double(v), 0x1.71547652b82fep+5);
    int k = int(round(z));
    double r = __dsub_rn(z, double(k));
    double a = __fma_rn(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    double b = __fma_rn(0x1.62e42ff0c52d6p-6, r, 1.);
    double poly = __fma_rn(a, __dmul_rn(r, r), b);
    unsigned long long bits = exp_scale_bits[k & 31] + (static_cast<unsigned long long>(k) << 47);
    return __double2float_rn(__dmul_rn(poly, __longlong_as_double(bits)));
}

extern "C" __global__ void q4_prepare_conv(const float *projected, const float *history,
        const float *weights, float *tail, float *prepared, int start) {
    constexpr int stride = 8256;
    int row = blockIdx.y, head = blockIdx.x, d = threadIdx.x, j = head * 128 + d;
    int pos = start + row;
    float sum = -0.f;
    #pragma unroll
    for (int lag = 3; lag >= 0; --lag) {
        if (pos >= lag) {
            float value = row >= lag ? projected[(row - lag) * stride + j]
                                     : history[((pos - lag) & 3) * 8192 + j];
            sum = __fadd_rn(sum, __fmul_rn(weights[(3 - lag) * 8192 + j], value));
        }
    }
    float activation = __fmul_rn(sum, __fdiv_rn(1.f, __fadd_rn(1.f, host_expf(-sum))));
    unsigned bits = __float_as_uint(activation);
    float u = __uint_as_float((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
    if (!isfinite(sum) || !isfinite(u)) {
        atomicExch(reinterpret_cast<unsigned *>(tail + gridDim.y * 64), 1u);
    }
    if (head < 32) {
        __shared__ float squares[128], factor;
        squares[d] = __fmul_rn(u, u);
        __syncthreads();
        if (d == 0) {
            float acc = -0.f;
            #pragma unroll 1
            for (int i = 0; i < 128; ++i) acc = __fadd_rn(acc, squares[i]);
            float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(1e-6f, acc)));
            factor = head < 16 ? __fdiv_rn(inv, __fsqrt_rn(128.f)) : inv;
        }
        __syncthreads();
        u = __fmul_rn(u, factor);
    }
    prepared[row * stride + j] = u;
    if (head == 0 && d < 64) prepared[row * stride + 8192 + d] = tail[row * 64 + d];
}

// The CPU consumes the two gate vectors and the four newest convolution rows.
extern "C" __global__ void q4_gdn_host_fields(int n, const float *projected, float *packed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * 64) {
        packed[i] = projected[(i / 64) * 8256 + 8192 + i % 64];
    } else if (i < n * 64 + 4 * 8192) {
        int j = i - n * 64;
        packed[i] = projected[(n - 4 + j / 8192) * 8256 + j % 8192];
    }
}

template<int K, int M, bool Down, bool TokenInput = false>
static __device__ void expert_eight_kernel(const Projection *desc, const ExpertPanel<8> *panels,
                                           const float *input, float *out) {
    const auto &panel = panels[blockIdx.y];
    switch (panel.count) {
        case 1: expert_rows<4,1,K,M,Down,TokenInput>(desc,panel,input,out); break;
        case 2: expert_rows<4,2,K,M,Down,TokenInput>(desc,panel,input,out); break;
        case 3: expert_rows<4,3,K,M,Down,TokenInput>(desc,panel,input,out); break;
        case 4: expert_rows<4,4,K,M,Down,TokenInput>(desc,panel,input,out); break;
        case 5: expert_rows<4,5,K,M,Down,TokenInput>(desc,panel,input,out); break;
        case 6: expert_rows<4,6,K,M,Down,TokenInput>(desc,panel,input,out); break;
        case 7: expert_rows<4,7,K,M,Down,TokenInput>(desc,panel,input,out); break;
        case 8: expert_rows<4,8,K,M,Down,TokenInput>(desc,panel,input,out); break;
    }
}
extern "C" __global__ void q4_expert_eight_gate_up(const Projection *desc, const ExpertPanel<8> *panels,
                                                   const float *input, float *out) {
    expert_eight_kernel<2048,512,false>(desc,panels,input,out);
}
extern "C" __global__ void q4_expert_eight_down(const Projection *desc, const ExpertPanel<8> *panels,
                                                const float *input, float *out) {
    expert_eight_kernel<512,2048,true>(desc,panels,input,out);
}

extern "C" __global__ void q4_hyper_down16(const float *x, const __nv_bfloat16 *w,
                                           const float *silu, float *out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 2;
    dense_panel<8192,16,2,true>(x,w + row*8192,out+row,256,silu);
}
extern "C" __global__ void q4_hyper_mix16(const float *x, const __nv_bfloat16 *w, float *out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    dense_panel<256,16>(x,w + row*256,out+row,8192);
}
extern "C" __global__ void q4_attention_out_proj16(const float *x, const __nv_bfloat16 *w, float *out) {
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    dense_panel<4096,16>(x,w + row*4096,out+row,2048);
}

extern "C" __global__ void q4_quantize_gate_tokens(const Projection *desc, const float *x, float *out) {
    const int offset = blockIdx.y * 2048;
    quantize_row(2048, x + offset, desc[0].input_scale, out + offset);
}
extern "C" __global__ void q4_gate_up_token_input(const Projection *desc, const ExpertPanel<8> *panels,
                                                  const float *x, float *out) {
    expert_eight_kernel<2048,512,false,true>(desc,panels,x,out);
}

// This entry point receives finite, bounded projection values/weights only.
// Match the reference's integer BF16 rounding even near subnormal boundaries.
static __device__ float query_bf16(float x) {
    unsigned b = __float_as_uint(x);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}
extern "C" __global__ void q4_prepare_query_heads(const float *projected,
        const float2 *coeff, const float *weight, float *queries) {
    int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    float x = projected[t*9856 + h*512 + d];
    __shared__ float tmp[256], inv;
    tmp[d] = __fmul_rn(x, x);
    __syncthreads();
    if (d == 0) {
        float sum = -0.f;
        #pragma unroll 1
        for (int j=0; j<256; ++j) sum = __fadd_rn(sum,tmp[j]);
        inv = __fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(1e-6f,__fdiv_rn(sum,256.f))));
    }
    __syncthreads();
    float v = query_bf16(__fmul_rn(__fmul_rn(x,inv),__fadd_rn(1.f,weight[d])));
    tmp[d] = v;
    __syncthreads();
    if (d < 64) {
        int j = d & 31;
        float2 sc = coeff[t*32+j];
        float a = tmp[j], b = tmp[j+32];
        if (d < 32)
            v = query_bf16(__fsub_rn(query_bf16(__fmul_rn(a,sc.y)), query_bf16(__fmul_rn(b,sc.x))));
        else
            v = query_bf16(__fadd_rn(query_bf16(__fmul_rn(b,sc.y)), query_bf16(__fmul_rn(a,sc.x))));
    }
    queries[t*4096+h*256+d] = v;
}

extern "C" __global__ void q4_pack_qsa_fields(const unsigned *projected, unsigned *packed) {
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const unsigned *row = projected + t*9856;
    const int i = h*256 + d;
    if (i < 1664) packed[t*1664+i] = row[8192+i];
    const bool invalid = (row[h*512+d] & 0x7fffffffu) > 0x4f800000u;
    const int reject = __syncthreads_or(invalid);
    if (d == 0) packed[gridDim.y*1664+t*16+h] = reject != 0;
}
