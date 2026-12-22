// Muse Glimmer 1.5: BF16 residual stream, 32 query heads, two KV heads of width 128.
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

using bf = __nv_bfloat16;

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// warp_sum for 32 values at once. Lane p ends up with the sum of value p.
// Each level adds the same pairs as warp_sum, but only one lane of a pair
// keeps each result, so this takes 31 shuffles rather than 160.
__device__ __forceinline__ float warp_sum32(float (&x)[32]) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        bool high = lane & d;
#pragma unroll
        for (int i = 0; i < d; i++) {
            float keep = high ? x[i + d] : x[i], send = high ? x[i] : x[i + d];
            x[i] = keep + __shfl_xor_sync(0xffffffff, send, d);
        }
    }
    return x[0];
}

// 256 threads per row.
__device__ float rms(const bf *x, int width, float eps) {
    __shared__ float sums[8];
    int i = threadIdx.x;
    float sum = 0;
    for (int j = i; j < width; j += 256) {
        float a = float(x[j]);
        sum += a * a;
    }
    sum = warp_sum(sum);
    if (!(i & 31)) sums[i / 32] = sum;
    __syncthreads();
    float total = warp_sum((i & 31) < 8 ? sums[i & 31] : 0.f);
    return rsqrtf(total / width + eps);
}

extern "C" __global__ void mg_norm(const bf *x, const bf *w, bf *out, int width,
                                   float eps, int centered, int residual) {
    x += blockIdx.x * width;
    out += blockIdx.x * width;
    float inv = rms(x, width, eps);
    for (int j = threadIdx.x; j < width; j += 256) {
        float weight = w ? float(w[j]) + centered : 1.f;
        bf y = bf(float(x[j]) * inv * weight);
        out[j] = residual ? out[j] + y : y;
    }
}

// Store E2M1 * E4M3 exactly in BF16. The per-tensor input scale is folded
// into the weight global scale at load time, before the GEMV's BF16 cast.
extern "C" __global__ void mg_quantize(const bf *x, bf *out, int n, float global) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= n) return;
    float a = float(x[j]), mx = fabsf(a);
    for (int d = 8; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(__activemask(), mx, d, 16));
    float sc = float(__nv_fp8_e4m3(fmaxf(mx / (6.f * global), 1.f / 512.f)));
    out[j] = bf(float(__nv_fp4_e2m1(a / (sc * global))) * sc);
}

extern "C" __global__ void mg_swiglu(bf *gate, const bf *up) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float a = float(gate[j]);
    gate[j] = bf(a / (1.f + expf(-a))) * up[j];
}

// One warp per head. Q alone is rescaled. NeoX rotates halves on local layers.
__device__ __forceinline__ void qkv(bf *q, const bf *k, const bf *v, bf *keys, bf *values, int pos,
                                    int capacity, float theta, int depth) {
    int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    int src = row * 256 + (h - 32) * 128;
    int dst = ((pos + row) % capacity) * 256 + (h - 32) * 128;
    const bf *x = h < 32 ? q + row * 4096 + h * 128 : k + src;
    bf *y = h < 32 ? q + row * 4096 + h * 128 : keys + dst;
    float a[4], sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = float(x[lane + i * 32]);
        sum += a[i] * a[i];
    }
    float inv = rsqrtf(warp_sum(sum) / 128.f + 1e-5f);
    bf z[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        z[i] = bf(a[i] * inv);
        if (h < 32) z[i] = bf(float(z[i]) * 3.87f);
        else values[dst + lane + i * 32] = v[src + lane + i * 32];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int j = lane + i * 32;
        bf lo = z[i], hi = z[i+2];
        if (theta > 0) {
            float s, c;
            sincosf((pos + depth) / powf(theta, j / 64.f), &s, &c);
            lo = __hsub(__hmul_rn(z[i], bf(c)), __hmul_rn(z[i+2], bf(s)));
            hi = __hadd(__hmul_rn(z[i+2], bf(c)), __hmul_rn(z[i], bf(s)));
        }
        y[j] = lo;
        y[j + 64] = hi;
    }
}
extern "C" __global__ void mg_qkv(bf *q, const bf *k, const bf *v, bf *keys, bf *values, int pos,
                                  int capacity, float theta) {
    qkv(q, k, v, keys, values, pos, capacity, theta, blockIdx.y);
}

#include "muse_glimmer_decode.cuh"
// Siblings have separate physical slots but share a logical position.
extern "C" __global__ void step_qkv(bf *q, const bf *k, const bf *v, bf *keys, bf *values,
                                    const Step *st, int capacity, float theta) {
    qkv(q, k, v, keys, values, st->pos, capacity, theta, st->depth[blockIdx.y]);
}
#include "muse_glimmer_dp4a.cuh"
#include "muse_glimmer_stripes.cuh"
#include "muse_glimmer_prefill.cuh"
#include "muse_glimmer_fast.cuh"
#include "muse_glimmer_step.cuh"
#include "muse_glimmer_masked.cuh"
#include "muse_glimmer_flash.cuh"

extern "C" __global__ void mg_logits(const bf *head, float *out, int n) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < n) out[j] = soft_cap(head[j]);
}
