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
