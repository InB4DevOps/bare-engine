// Qwen3-MoE kernels (model_type "qwen3_moe"). Everything model-agnostic (RMSNorm, KV
// writes, attention, NVFP4 MoE experts, LM head, argmax) is shared with inkling2.cu /
// prefill_mma.cu; this module only holds what Qwen3-MoE needs on top.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float val) {
    __nv_bfloat16 b = __float2bfloat16(val);
    return __nv_bfloat16_raw(b).x;
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte) {
    __half2 h = __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
    return __half22float2(h);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t s = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    float val;
    if (exp == 0) {
        val = ldexpf((float)mant * 0.125f, -6);
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return s ? -val : val;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// out[t][:] = table[ids[t]][:]  (grid: m, block: 256)
extern "C" __global__ void qwen_embed_rows_bf16(
    const uint16_t* __restrict__ table,
    const int* __restrict__ ids,
    int hidden,
    uint16_t* __restrict__ out
) {
    int t = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)ids[t] * hidden);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * hidden);
    for (int i = threadIdx.x; i < (hidden >> 3); i += blockDim.x) dst[i] = __ldg(&src[i]);
}

// In-place NeoX RoPE over x[t][h][head_dim] at positions base_pos + t (base_pos read on
// device so the launch can live in a CUDA graph). inv_freq_i = theta^(-2i / head_dim).
// Grid: (m, n_heads), block: head_dim / 2.
extern "C" __global__ void qwen_rope_neox_bf16(
    uint16_t* __restrict__ x,
    const int* __restrict__ base_pos_ptr,
    int n_heads,
    int head_dim,
    float theta
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x;
    int half = head_dim >> 1;
    if (i >= half) return;
    float pos = (float)(*base_pos_ptr + t);
    float inv_freq = powf(theta, -2.0f * (float)i / (float)head_dim);
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    uint16_t* xh = x + ((size_t)t * n_heads + h) * head_dim;
    float a = bf16_to_f32(xh[i]);
    float b = bf16_to_f32(xh[i + half]);
    xh[i] = f32_to_bf16(a * c - b * s);
    xh[i + half] = f32_to_bf16(b * c + a * s);
}

// Qwen3-MoE routing: softmax over all experts, top-8, optional renormalization of the
// selected weights (norm_topk_prob). One warp per token. Ties pick the lowest index.
extern "C" __global__ void qwen_route_softmax_topk8(
    const float* __restrict__ logits,  // [m][n_experts]
    int n_experts,
    int renorm,
    int* __restrict__ topk_ids,        // [m][8]
    float* __restrict__ topk_weights   // [m][8]
) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    const float* l = logits + (size_t)t * n_experts;
    float mx = -1e30f;
    for (int e = lane; e < n_experts; e += 32) mx = fmaxf(mx, l[e]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    float z = 0.0f;
    for (int e = lane; e < n_experts; e += 32) z += __expf(l[e] - mx);
    z = warp_sum(z);

    // Each lane keeps its best candidate among unpicked experts; 8 warp-wide argmax rounds.
    __shared__ int picked[8];
    __shared__ float pw[8];
    for (int k = 0; k < 8; ++k) {
        float best = -1e30f;
        int bi = 0x7FFFFFFF;
        for (int e = lane; e < n_experts; e += 32) {
            bool taken = false;
            for (int j = 0; j < k; ++j) taken |= (picked[j] == e);
            if (!taken && (l[e] > best || (l[e] == best && e < bi))) {
                best = l[e];
                bi = e;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ob = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ob > best || (ob == best && oi < bi)) {
                best = ob;
                bi = oi;
            }
        }
        if (lane == 0) {
            picked[k] = bi;
            pw[k] = __expf(best - mx) / z;
        }
        __syncwarp();
    }
    if (lane == 0) {
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) s += pw[k];
        float inv = (renorm && s > 0.0f) ? 1.0f / s : 1.0f;
        for (int k = 0; k < 8; ++k) {
            topk_ids[t * 8 + k] = picked[k];
            topk_weights[t * 8 + k] = pw[k] * inv;
        }
    }
}

// NVFP4 dense linear for decode / verify batches (m <= 8):
// out[t][n] = gscale * sum_k x[t][k] * e2m1(w[n][k]) * e4m3(scale[n][k/16]).
// One warp per output row; lane-strided 16-element blocks. Grid: ceil(n / 8), block 256.
extern "C" __global__ void qwen_linear_nvfp4_batched_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,      // [n][k/2]
    const uint8_t* __restrict__ scale,  // [n][k/16]
    const float* __restrict__ gscale,   // [1]
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n) return;
    const uint2* wr = reinterpret_cast<const uint2*>(w + (size_t)row * (k >> 1));
    const uint8_t* sr = scale + (size_t)row * (k >> 4);
    int kb = k >> 4;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = lane; b < kb; b += 32) {
        float sc = fp8_e4m3_to_f32(__ldg(&sr[b]));
        uint2 wv = __ldg(&wr[b]);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = e2m1x2_to_f32x2(wb[j]);
            wf[2 * j] = f.x * sc;
            wf[2 * j + 1] = f.y * sc;
        }
        for (int t = 0; t < m_tokens; ++t) {
            const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)t * k + b * 16);
            uint4 x0 = __ldg(&xb[0]);
            uint4 x1 = __ldg(&xb[1]);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float s = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f0 = __bfloat1622float2(p0[q]);
                float2 f1 = __bfloat1622float2(p1[q]);
                s += f0.x * wf[2 * q] + f0.y * wf[2 * q + 1] + f1.x * wf[8 + 2 * q] + f1.y * wf[8 + 2 * q + 1];
            }
            acc[t] += s;
        }
    }
    float g = gscale[0];
    for (int t = 0; t < m_tokens; ++t) {
        float s = warp_sum(acc[t]);
        if (lane == 0) out[(size_t)t * n + row] = f32_to_bf16(s * g);
    }
}

// x[i] = bf16(x[i] + y[i])
extern "C" __global__ void qwen_residual_add_bf16(uint16_t* __restrict__ x, const uint16_t* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(y[i]));
}
