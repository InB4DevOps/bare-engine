#include <cuda_bf16.h>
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

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw2) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// Per-row BF16 -> FP8 E4M3 quantization on GPU:
// Grid: (n, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void quantize_bf16_to_fp8_rowwise(
    const uint16_t* __restrict__ w_bf16,
    int n,
    int k,
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ row_scales
) {
    int row = blockIdx.x;
    if (row >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const uint16_t* src = w_bf16 + (size_t)row * k;
    uint8_t* dst = w_fp8 + (size_t)row * k;

    float local_max = 0.0f;
    for (int j = tid; j < k; j += blockDim.x) {
        float v = fabsf(bf16_to_f32(src[j]));
        local_max = fmaxf(local_max, v);
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float smem_max[4];
    if (lane == 0) smem_max[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
        float sc = (m > 0.0f) ? (m / 448.0f) : 1.0f;
        row_scales[row] = sc;
        smem_max[0] = (m > 0.0f) ? (448.0f / m) : 0.0f;
    }
    __syncthreads();

    float inv_scale = smem_max[0];
    for (int j = tid; j < k; j += blockDim.x) {
        float v = bf16_to_f32(src[j]) * inv_scale;
        __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        dst[j] = static_cast<uint8_t>(q);
    }
}

template <bool OUT_F32, typename OutT>
__device__ __forceinline__ void linear_fp8_batched_warp_impl(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    int m_tokens,
    int k,
    int n,
    OutT* __restrict__ out,
    int block_row
) {
    int lane = threadIdx.x & 31;
    int row0 = block_row * 2;
    int row1 = row0 + 1;
    if (row0 >= n) return;

    if (row1 < n && (k & 7) == 0 && m_tokens <= 8) {
        int k8 = k >> 3;
        const uint2* w0_8 = reinterpret_cast<const uint2*>(w + (size_t)row0 * k);
        const uint2* w1_8 = reinterpret_cast<const uint2*>(w + (size_t)row1 * k);
        float sc0 = row_scales[row0];
        float sc1 = row_scales[row1];
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int i = lane; i < k8; i += 32) {
            uint2 wv0 = __ldg(&w0_8[i]);
            uint2 wv1 = __ldg(&w1_8[i]);
            const uint16_t* wp0 = reinterpret_cast<const uint16_t*>(&wv0);
            const uint16_t* wp1 = reinterpret_cast<const uint16_t*>(&wv1);
            float2 w0_0 = fp8x2_to_f32x2(wp0[0]);
            float2 w0_1 = fp8x2_to_f32x2(wp0[1]);
            float2 w0_2 = fp8x2_to_f32x2(wp0[2]);
            float2 w0_3 = fp8x2_to_f32x2(wp0[3]);
            float2 w1_0 = fp8x2_to_f32x2(wp1[0]);
            float2 w1_1 = fp8x2_to_f32x2(wp1[1]);
            float2 w1_2 = fp8x2_to_f32x2(wp1[2]);
            float2 w1_3 = fp8x2_to_f32x2(wp1[3]);

            for (int t = 0; t < m_tokens; ++t) {
                const uint4* xt8 = reinterpret_cast<const uint4*>(x + (size_t)t * k);
                uint4 xv = __ldg(&xt8[i]);
                const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp2[0]);
                float2 xf1 = __bfloat1622float2(xp2[1]);
                float2 xf2 = __bfloat1622float2(xp2[2]);
                float2 xf3 = __bfloat1622float2(xp2[3]);
                acc0[t] += xf0.x * w0_0.x + xf0.y * w0_0.y
                         + xf1.x * w0_1.x + xf1.y * w0_1.y
                         + xf2.x * w0_2.x + xf2.y * w0_2.y
                         + xf3.x * w0_3.x + xf3.y * w0_3.y;
                acc1[t] += xf0.x * w1_0.x + xf0.y * w1_0.y
                         + xf1.x * w1_1.x + xf1.y * w1_1.y
                         + xf2.x * w1_2.x + xf2.y * w1_2.y
                         + xf3.x * w1_3.x + xf3.y * w1_3.y;
            }
        }

        for (int t = 0; t < m_tokens; ++t) {
            float s0 = warp_reduce_sum(acc0[t]) * sc0;
            float s1 = warp_reduce_sum(acc1[t]) * sc1;
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    out[(size_t)t * n + row0] = s0;
                    out[(size_t)t * n + row1] = s1;
                } else {
                    out[(size_t)t * n + row0] = f32_to_bf16(s0);
                    out[(size_t)t * n + row1] = f32_to_bf16(s1);
                }
            }
        }
        return;
    }

    int end_row = min(row1 + 1, n);
    for (int row = row0; row < end_row; ++row) {
        const uint8_t* wrow = w + (size_t)row * k;
        float sc = row_scales[row];
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if ((k & 7) == 0) {
            int k8 = k >> 3;
            const uint2* w8 = reinterpret_cast<const uint2*>(wrow);
            for (int i = lane; i < k8; i += 32) {
                uint2 wv = __ldg(&w8[i]);
                const uint16_t* wp2 = reinterpret_cast<const uint16_t*>(&wv);
                float2 wf0 = fp8x2_to_f32x2(wp2[0]);
                float2 wf1 = fp8x2_to_f32x2(wp2[1]);
                float2 wf2 = fp8x2_to_f32x2(wp2[2]);
                float2 wf3 = fp8x2_to_f32x2(wp2[3]);
                for (int t = 0; t < m_tokens; ++t) {
                    const uint4* xt8 = reinterpret_cast<const uint4*>(x + (size_t)t * k);
                    uint4 xv = __ldg(&xt8[i]);
                    const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf0 = __bfloat1622float2(xp2[0]);
                    float2 xf1 = __bfloat1622float2(xp2[1]);
                    float2 xf2 = __bfloat1622float2(xp2[2]);
                    float2 xf3 = __bfloat1622float2(xp2[3]);
                    acc[t] += xf0.x * wf0.x + xf0.y * wf0.y
                            + xf1.x * wf1.x + xf1.y * wf1.y
                            + xf2.x * wf2.x + xf2.y * wf2.y
                            + xf3.x * wf3.x + xf3.y * wf3.y;
                }
            }
        } else {
            for (int i = lane; i < k; i += 32) {
                float2 f2 = fp8x2_to_f32x2((uint16_t)__ldg(&wrow[i]));
                for (int t = 0; t < m_tokens; ++t) {
                    acc[t] += bf16_to_f32(__ldg(&x[(size_t)t * k + i])) * f2.x;
                }
            }
        }
        for (int t = 0; t < m_tokens; ++t) {
            float s = warp_reduce_sum(acc[t]) * sc;
            if (lane == 0) {
                if constexpr (OUT_F32) out[(size_t)t * n + row] = s;
                else out[(size_t)t * n + row] = f32_to_bf16(s);
            }
        }
    }
}

extern "C" __global__ void linear_fp8_batched_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    linear_fp8_batched_warp_impl<false>(x, w, row_scales, m_tokens, k, n, out, blockIdx.x);
}

extern "C" __global__ void linear_fp8_batched_f32(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_scales,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    linear_fp8_batched_warp_impl<true>(x, w, row_scales, m_tokens, k, n, out, blockIdx.x);
}

#define GEMM_MAX_SEGS 8

struct GemmSegsFp8Desc {
    unsigned long long w[GEMM_MAX_SEGS];
    unsigned long long s[GEMM_MAX_SEGS];
    unsigned long long o[GEMM_MAX_SEGS];
    int n[GEMM_MAX_SEGS];
    int xsel[GEMM_MAX_SEGS];
    int start[GEMM_MAX_SEGS];
    int count;
};

__device__ __forceinline__ const uint16_t* gemm_pick_x(
    const uint16_t* x0,
    const uint16_t* x1,
    const uint16_t* x2,
    int sel
) {
    return (sel == 0) ? x0 : ((sel == 1) ? x1 : x2);
}

template <int MT, int R, int U>
__device__ __forceinline__ void linear_seg_fp8_impl(
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2,
    int k,
    const GemmSegsFp8Desc& segs
) {
    int g = blockIdx.x * R;
    int s_idx = 0;
    for (int i = 1; i < segs.count; ++i) {
        if (g >= segs.start[i]) s_idx = i;
    }
    int local0 = g - segs.start[s_idx];
    int n = segs.n[s_idx];
    if (local0 >= n) return;
    int nrow = min(R, n - local0);

    const uint16_t* x = gemm_pick_x(x0, x1, x2, segs.xsel[s_idx]);
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(segs.w[s_idx]);
    const float* scbase = reinterpret_cast<const float*>(segs.s[s_idx]);
    uint16_t* obase = reinterpret_cast<uint16_t*>(segs.o[s_idx]);

    int lane = threadIdx.x & 31;
    int k8 = k >> 3;

    const uint2* w8[R];
    float sc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < nrow) {
            w8[r] = reinterpret_cast<const uint2*>(wbase + (size_t)(local0 + r) * k);
            sc[r] = scbase[local0 + r];
        } else {
            w8[r] = nullptr;
            sc[r] = 0.0f;
        }
    }

    const uint4* x8[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        x8[t] = reinterpret_cast<const uint4*>(x + (size_t)t * k);
    }

    float acc[R][MT];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
    }

    int i = lane;
    for (; i + 32 * (U - 1) < k8; i += 32 * U) {
        uint2 wv[U][R];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                wv[u][r] = (r < nrow) ? __ldg(&w8[r][i + 32 * u]) : make_uint2(0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                uint4 xv = __ldg(&x8[t][i + 32 * u]);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r >= nrow) continue;
                    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv[u][r]);
                    float2 w0 = fp8x2_to_f32x2(wp[0]);
                    float2 w1 = fp8x2_to_f32x2(wp[1]);
                    float2 w2 = fp8x2_to_f32x2(wp[2]);
                    float2 w3 = fp8x2_to_f32x2(wp[3]);
                    acc[r][t] += xf0.x * w0.x + xf0.y * w0.y
                               + xf1.x * w1.x + xf1.y * w1.y
                               + xf2.x * w2.x + xf2.y * w2.y
                               + xf3.x * w3.x + xf3.y * w3.y;
                }
            }
        }
    }
    for (; i < k8; i += 32) {
        uint2 wv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = (r < nrow) ? __ldg(&w8[r][i]) : make_uint2(0, 0);
        }
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            uint4 xv = __ldg(&x8[t][i]);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= nrow) continue;
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv[r]);
                float2 w0 = fp8x2_to_f32x2(wp[0]);
                float2 w1 = fp8x2_to_f32x2(wp[1]);
                float2 w2 = fp8x2_to_f32x2(wp[2]);
                float2 w3 = fp8x2_to_f32x2(wp[3]);
                acc[r][t] += xf0.x * w0.x + xf0.y * w0.y
                           + xf1.x * w1.x + xf1.y * w1.y
                           + xf2.x * w2.x + xf2.y * w2.y
                           + xf3.x * w3.x + xf3.y * w3.y;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= nrow) continue;
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            float s = warp_reduce_sum(acc[r][t]) * sc[r];
            if (lane == 0) {
                obase[(size_t)t * n + local0 + r] = f32_to_bf16(s);
            }
        }
    }
}

#define DEFINE_LINEAR_SEG_FP8(NAME, MT, R, U)                                           \
    extern "C" __global__ void NAME(                                                  \
        const uint16_t* __restrict__ x0,                                              \
        const uint16_t* __restrict__ x1,                                              \
        const uint16_t* __restrict__ x2,                                              \
        int k,                                                                        \
        GemmSegsFp8Desc segs                                                          \
    ) {                                                                               \
        linear_seg_fp8_impl<MT, R, U>(x0, x1, x2, k, segs);                           \
    }

DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m1, 1, 2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m2, 2, 2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m3, 3, 2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m4, 4, 2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m5, 5, 2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m6, 6, 2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m7, 7, 2, 2)
DEFINE_LINEAR_SEG_FP8(linear_seg_fp8_m8, 8, 2, 2)
