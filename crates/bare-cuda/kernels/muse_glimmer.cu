// Muse Glimmer 1.5: BF16 residual stream, 32 query heads, two KV heads of width 128.
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdint.h>

using bf = __nv_bfloat16;

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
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

extern "C" __global__ void mg_embed(const uint8_t *w, const __nv_fp8_e4m3 *sc,
                                    const float *global, bf *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 6656 / 2) return;
    float2 pair = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(w[i], __NV_E2M1)));
    float scale = float(sc[i / 8]) * *global;
    out[2*i] = bf(pair.x * scale);
    out[2*i+1] = bf(pair.y * scale);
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
extern "C" __global__ void mg_qkv(bf *q, const bf *k, const bf *v, bf *keys, bf *values,
                                  int pos, int capacity, float theta) {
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
            sincosf((pos + row) / powf(theta, j / 64.f), &s, &c);
            lo = __hsub(__hmul_rn(z[i], bf(c)), __hmul_rn(z[i+2], bf(s)));
            hi = __hadd(__hmul_rn(z[i+2], bf(c)), __hmul_rn(z[i], bf(s)));
        }
        y[j] = lo;
        y[j + 64] = hi;
    }
}

// Eight warps stream disjoint keys, then merge online softmax states.
extern "C" __global__ void mg_attention(const bf *q, const bf *keys, const bf *values,
    const bf *gate, bf *out, int pos, int capacity, int window) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int h = blockIdx.x, row = blockIdx.y, end = pos + row + 1;
    int start = window ? max(0, end - window) : 0;
    int qi = (row * 32 + h) * 128 + lane;
    float mx = -INFINITY, den = 0, acc[4] = {}, query[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) query[i] = float(q[qi + i * 32]);
    for (int t = start + warp; t < end; t += 8) {
        int offset = (t % capacity) * 256 + (h / 16) * 128 + lane;
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += query[i] * float(keys[offset + i * 32]);
        float score = warp_sum(dot) * 0.08838834765f;
        float next = fmaxf(mx, score), alpha = expf(mx - next), beta = expf(score - next);
        den = den * alpha + beta;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            acc[i] = acc[i] * alpha + beta * float(values[offset + i * 32]);
        mx = next;
    }
    __shared__ float maxima[8], sums[8], partial[8][128];
    if (!lane) { maxima[warp] = mx; sums[warp] = den; }
    for (int i = 0; i < 4; ++i) partial[warp][lane + i * 32] = acc[i];
    __syncthreads();
    int d = threadIdx.x;
    if (d >= 128) return;
    float top = maxima[0], sum = 0, val = 0;
    for (int w = 1; w < 8; ++w) top = fmaxf(top, maxima[w]);
    for (int w = 0; w < 8; ++w) {
        float factor = expf(maxima[w] - top);
        sum += factor * sums[w];
        val += factor * partial[w][d];
    }
    int j = (row * 32 + h) * 128 + d;
    out[j] = bf(val / sum) * bf(1.f / (1.f + expf(-float(gate[j]))));
}

extern "C" __global__ void mg_logits(const bf *head, float *out, int n) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < n) out[j] = 20.f * tanhf(float(head[j]) * (0.19611613513818404f / 20.f));
}
