#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "nvfp4_mma.cuh"

// BF16 -> E4M3. Unlike the weight-only FP8 path this is dynamic token
// quantization, including vLLM's minimum scale for tiny (and zero) rows.
extern "C" __global__ void qwen35_quant_fp8(
    const __nv_bfloat16* x, uint8_t* q, float* scales, uint32_t k
) {
    size_t base = (size_t)blockIdx.x * k;
    float amax = 0;
    for (size_t j = threadIdx.x; j < k; j += blockDim.x)
        amax = fmaxf(amax, fabsf(__bfloat162float(x[base + j])));
    for (int d = 16; d; d >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    __shared__ float maxima[4];
    if (threadIdx.x % 32 == 0) maxima[threadIdx.x / 32] = amax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    float scale = fmaxf(row_max / 448.f, 1.f / (448.f * 512.f));
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
    for (size_t j = threadIdx.x; j < k; j += blockDim.x) {
        q[base + j] = __nv_cvt_float_to_fp8(__bfloat162float(x[base + j]) / scale,
                                             __NV_SATFINITE, __NV_E4M3);
    }
}

__device__ __forceinline__ float reciprocal_ftz(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Each thread packs one group. Preserve the native quantizer's reciprocal
// sequence: x * rcp(sf * rcp(global)) can break E2M1 midpoint ties differently
// from x * global / sf. A scale that rounds down to zero clears the group.
extern "C" __global__ void qwen35_quant_nvfp4(
    const __nv_bfloat16* x, uint8_t* q, uint8_t* scales, uint32_t k, const float* input_global
) {
    uint32_t group = blockIdx.y * blockDim.x + threadIdx.x;
    if (group >= k / 16) return;
    size_t idx = (size_t)blockIdx.x * (k / 16) + group;
    float vals[16], amax = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __bfloat162float(x[idx * 16 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    float global = *input_global;
    __nv_fp8_e4m3 sf(global * (amax * reciprocal_ftz(6.f)));
    scales[idx] = sf.__x;
    float mul = sf.__x ? reciprocal_ftz(float(sf) * reciprocal_ftz(global)) : 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair = make_float2(vals[2*i] * mul, vals[2*i+1] * mul);
        q[idx * 8 + i] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
    }
}

// Each lane owns four matrix elements of a 16x8 output tile. Both native
// instructions consume 32 packed bytes of each A/B row per K step (four
// lane groups reading four bytes at a time in each 16-byte half).
template<bool NVFP4>
__device__ void projection(
    const uint32_t* aq, const uint32_t* w, const void* as, const void* ws,
    const float* input_global, const float* weight_global,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide
) {
    uint32_t lane = threadIdx.x % 32, group = lane / 4, sub = lane % 4;
    uint32_t m0 = blockIdx.x * 16;
    uint32_t n0 = (blockIdx.y * 4 + threadIdx.x / 32) * 8;
    if (n0 >= n) return;  // entire warp
    uint32_t row0 = min(m0 + group, m - 1);
    uint32_t row1 = min(m0 + group + 8, m - 1);
    uint32_t col = min(n0 + group, n - 1);
    uint32_t words = k / (NVFP4 ? 8 : 4);
    const uint32_t* a0 = aq + (size_t)row0 * words + sub;
    const uint32_t* a1 = aq + (size_t)row1 * words + sub;
    const uint32_t* b = w + (size_t)col * words + sub;
    float acc[4] = {};
    for (uint32_t j = 0; j < words; j += 8) {
        uint32_t a[4] = {a0[j], a1[j], a0[j+4], a1[j+4]};
        if constexpr (NVFP4) {
            uint32_t ar = (sub & 1) ? row1 : row0;
            size_t stride = k / 64;  // four consecutive scale bytes per MMA
            uint32_t sa = static_cast<const uint32_t*>(as)[ar * stride + j / 8];
            uint32_t sb = static_cast<const uint32_t*>(ws)[col * stride + j / 8];
            nq_mma_nvfp4(acc, a, b[j], b[j+4], sa, sb);
        } else {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[j]), "r"(b[j+4]));
        }
    }
    float alpha = 1.f;
    if constexpr (NVFP4) alpha = (1.f / *input_global) * (1.f / *weight_global);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t r = m0 + group + (i / 2) * 8;
        uint32_t c = n0 + sub * 2 + i % 2;
        if (r >= m || c >= n) continue;
        float val = acc[i];
        if constexpr (NVFP4) {
            val *= alpha;
        } else {
            val *= __bfloat162float(static_cast<const __nv_bfloat16*>(ws)[c]);
            val *= static_cast<const float*>(as)[r];
        }
        __nv_bfloat16 rounded = __float2bfloat16_rn(val);
        size_t index = (size_t)r * n + c;
        if (wide) static_cast<float*>(out)[index] = __bfloat162float(rounded);
        else static_cast<__nv_bfloat16*>(out)[index] = rounded;
    }
}

extern "C" __global__ void qwen35_project_fp8(
    const uint32_t* aq, const uint32_t* w, const float* as, const __nv_bfloat16* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide
) {
    projection<false>(aq, w, as, ws, nullptr, nullptr, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_nvfp4(
    const uint32_t* aq, const uint32_t* w, const uint8_t* as, const uint8_t* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide,
    const float* input_global, const float* weight_global
) {
    projection<true>(aq, w, as, ws, input_global, weight_global, m, k, n, out, wide);
}
