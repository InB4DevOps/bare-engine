// Single-token reference kernels for the native RadixArk text path. Operands
// in float workspaces have BF16-rounded values unless deliberately accumulated.
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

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

// One warp computes the same projection row for up to four prompt tokens.
// Each lane uses q4_dense's FMA order; only the weight load is shared.
extern "C" __global__ void q4_gdn_projections(int tokens, const float *x,
        const __nv_bfloat16 *qkv, const __nv_bfloat16 *a, const __nv_bfloat16 *b,
        const __nv_bfloat16 *z, float *out) {
    constexpr int width = 2048, stride = 8192 + 32 + 32 + 4096;
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int first_token = blockIdx.y * 4;
    const __nv_bfloat16 *w;
    if (row < 8192) w = qkv + row * width;
    else if (row < 8224) w = a + (row - 8192) * width;
    else if (row < 8256) w = b + (row - 8224) * width;
    else w = z + (row - 8256) * width;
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
            if (!lane) out[(first_token+t)*stride+row] = rounded(sum);
        }
    }
}

// The tile keeps normalization, mixing, gating and injection on the stream.
// Dot products preserve q4_dense's FP32 lane ordering and BF16 boundaries.
// Normalization reproduces the scalar fold of separately rounded squares, so
// products are staged and folded strictly in index order on one lane.
static constexpr int H = 2048;
extern "C" __global__ void q4_hyper_norm(int tokens, const float *x,
        const __nv_bfloat16 *w, float *out) {
    __shared__ float products[4 * H];
    int token = blockIdx.x;
    if (token >= tokens) return;
    int t = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float *src = x + token * 4 * H + t * H;
    for (int i = lane; i < H; i += 32) {
        float v = src[i];
        products[t * H + i] = __fmul_rn(v, v);
    }
    __syncwarp();
    float sum = 0;
    if (!lane)
        for (int i = 0; i < H; ++i)
            sum = __fadd_rn(sum, products[t * H + i]);
    sum = __shfl_sync(0xffffffff, sum, 0);
    float inv = 1.f / sqrtf(1e-6f + sum / H);
    for (int i = lane; i < H; i += 32) {
        float v = src[i];
        out[token * 4 * H + t * H + i] =
            rounded(v * inv * (1.f + __bfloat162float(w[t * H + i])));
    }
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

extern "C" __global__ void q4_hyper_down(int tokens, const float *x,
        const __nv_bfloat16 *w, const float *silu, float *out) {
    int first = blockIdx.y * 4, row = blockIdx.x * 8 + threadIdx.x / 32;
    float sums[4] = {};
    hyper_dot4<4*H>(tokens - first, x + first * 4 * H, w + row * 4 * H, sums);
    for (int t = 0; t < 4 && first + t < tokens; ++t) {
        float scaled = sums[t] * 0.25f;
        if (threadIdx.x % 32 == 0) {
            // Scaling can leave the BF16 grid only in the subnormal range.
            // There expf(-scaled) rounds to 1, so scalar SiLU is scaled/2.
            unsigned bits = __float_as_uint(scaled);
            float value = (bits & 0xffff) ? scaled * 0.5f : silu[bits >> 16];
            out[(first + t) * 256 + row] = rounded(value);
        }
    }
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

// Three descriptors per selected expert, in gate, up, down order. A prefill
// tile carries eight selected experts per token; projections retain separate
// activation scales even where gate and up consume the same token vector.
struct Projection {
    const unsigned char *weight, *scales;
    float input_scale, weight_scale;
};
static_assert(sizeof(Projection) == 24);

extern "C" __global__ void q4_batch_quantize(int down, const Projection *projections,
                                              const float *x, float *out) {
    int job = blockIdx.y;
    int cols = down ? 512 : 2048;
    int index = down ? 3*job + 2 : 3*(job/2) + job%2;
    int src = down ? job : job/16;
    quantize_row(cols, x + src*cols, projections[index].input_scale, out + job*cols);
}

extern "C" __global__ void q4_batch_expert(int down, const Projection *projections,
                                            const float *x, float *out) {
    int job = blockIdx.y;
    int rows = down ? 2048 : 512, cols = down ? 512 : 2048;
    int index = down ? 3*job + 2 : 3*(job/2) + job%2;
    Projection p = projections[index];
    expert_dot(rows, cols, x + job*cols, p.weight, p.scales, p.weight_scale, out + job*rows);
}

extern "C" __global__ void q4_batch_swiglu(const float *gate_up, const float *silu, float *activated) {
    int job = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float g = gate_up[job*1024+d], u = gate_up[job*1024+512+d];
    activated[job*512+d] = rounded(silu[__float_as_uint(g) >> 16] * u);
}

extern "C" __global__ void q4_batch_reduce(const float *experts, const float *weights, float *out) {
    int token = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    // Keep both roundings and the scalar router's slot order.
    for (int i = token * 8; i < (token + 1) * 8; ++i)
        sum = __fadd_rn(sum, __fmul_rn(weights[i], experts[i*2048+d]));
    out[token*2048+d] = sum;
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

// The caller passes only selected causal positions, including any incomplete
// trailing group. Width 256, two KV heads shared by 16 query heads.
extern "C" __global__ void q4_scores(int n, const int *ids, const float *q,
                                      const __nv_bfloat16 *keys, float *scores) {
    int entry = blockIdx.x * 8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (entry >= 16*n) return;
    int head = entry/n;
    size_t off = (size_t)ids[entry % n]*512 + (head/8)*256;
    float dot = 0;
    for (int d = lane; d < 256; d += 32) dot = fmaf(q[head*256+d], __bfloat162float(keys[off+d]), dot);
    dot = warp_sum(dot);
    if (!lane) scores[entry] = dot / 16.0f;
}

extern "C" __global__ void q4_softmax(int n, float *scores) {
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

extern "C" __global__ void q4_values(int n, const int *ids, const float *scores,
                                      const __nv_bfloat16 *values, float *out) {
    int head = blockIdx.x, d = threadIdx.x;
    float v = 0;
    for (int i=0; i<n; ++i) {
        size_t off = (size_t)ids[i]*512 + (head/8)*256 + d;
        v = fmaf(scores[head*n+i], __bfloat162float(values[off]), v);
    }
    out[head*256+d] = rounded(v);
}
