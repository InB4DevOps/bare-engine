#include <cuda_bf16.h>
#include <math_constants.h>

// One CTA per (query row, head). Only committed target context and the
// causal prefix of this draft block are visible. KV is [position, 2, 128].
extern "C" __global__ void qwen4_dflash_attention(
    const __nv_bfloat16* q, const __nv_bfloat16* context_k, const __nv_bfloat16* context_v,
    const __nv_bfloat16* block_k, const __nv_bfloat16* block_v, int context, __nv_bfloat16* out) {
    const int row = blockIdx.y, head = blockIdx.x, kv_offset = (head / 8) * 128;
    const int begin = max(0, context + row + 1 - 2048);
    const int count = context + row + 1 - begin;
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    __shared__ float scores[2048];
    __shared__ float reductions[256];
    q += (row * 16 + head) * 128;
    for (int i = warp; i < count; i += 8) {
        const int pos = begin + i;
        const auto* key = pos < context ? context_k + pos * 256 : block_k + (pos - context) * 256;
        float dot = 0.f;
        for (int d = lane; d < 128; d += 32)
            dot += __bfloat162float(q[d]) * __bfloat162float(key[kv_offset + d]);
        for (int shift = 16; shift; shift /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, shift);
        if (lane == 0) scores[i] = dot * 0.08838834764831844f;
    }
    __syncthreads();
    float hi = -CUDART_INF_F;
    for (int i = thread; i < count; i += 256) hi = fmaxf(hi, scores[i]);
    reductions[thread] = hi;
    __syncthreads();
    for (int s = 128; s; s /= 2) {
        if (thread < s) reductions[thread] = fmaxf(reductions[thread], reductions[thread+s]);
        __syncthreads();
    }
    hi = reductions[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = thread; i < count; i += 256) {
        scores[i] = expf(scores[i] - hi);
        sum += scores[i];
    }
    reductions[thread] = sum;
    __syncthreads();
    for (int s = 128; s; s /= 2) {
        if (thread < s) reductions[thread] += reductions[thread+s];
        __syncthreads();
    }
    if (thread < 128) {
        float acc = 0.f;
        for (int i = 0; i < count; ++i) {
            const int pos = begin + i;
            const auto* v = pos < context ? context_v + pos * 256 : block_v + (pos - context) * 256;
            acc += scores[i] * __bfloat162float(v[kv_offset + thread]);
        }
        out[(row * 16 + head) * 128 + thread] = __float2bfloat16_rn(acc / reductions[0]);
    }
}
