// Keep one lane per 16-scalar block; specialize the number of input rows.
template <int M, int U>
__device__ __forceinline__ void proj(const bf *__restrict__ x, const uint2 *__restrict__ w,
                                     const __nv_fp8_e4m3 *__restrict__ sc, const float *g, int k,
                                     int n, bf *out) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int stride = k / 16;
    w += r * stride;
    sc += r * stride;
    float acc[M] = {};
#pragma unroll U
    for (int i = lane; i < stride; i += 32) {
        uint2 wv = __ldcs(w + i);
        float scale = float(sc[i]);
        float a[16];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float2 pair =
                __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(((uint8_t *)&wv)[j], __NV_E2M1)));
            a[2 * j] = pair.x * scale;
            a[2 * j + 1] = pair.y * scale;
        }
#pragma unroll
        for (int t = 0; t < M; t++) {
            auto p = (const uint4 *)(x + t * k + i * 16);
            uint4 b[2] = {p[0], p[1]};
            float s = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 f = __bfloat1622float2(((const __nv_bfloat162 *)b)[j]);
                float2 h = __bfloat1622float2(((const __nv_bfloat162 *)b)[4 + j]);
                s += f.x * a[2 * j] + f.y * a[2 * j + 1] + h.x * a[8 + 2 * j] + h.y * a[9 + 2 * j];
            }
            acc[t] += s;
        }
    }
#pragma unroll
    for (int t = 0; t < M; t++) {
        float s = warp_sum(acc[t]);
        if (lane == 0)
            out[t * n + r] = bf(s * g[0]);
    }
}
#define PROJ(M, U)                                                                                 \
    extern "C" __global__ void projection##M(const bf *x, const uint2 *w, const __nv_fp8_e4m3 *sc, \
                                             const float *g, int k, int n, bf *out) {              \
        proj<M, U>(x, w, sc, g, k, n, out);                                                        \
    }
PROJ(1, 3)
PROJ(2, 2)
PROJ(3, 1)
PROJ(4, 1)
PROJ(5, 1)
PROJ(6, 1)
PROJ(7, 1)
PROJ(8, 1)
extern "C" __global__ void norm_fast(const bf *x, const bf *w, bf *out, int width, float eps,
                                     int centered, int residual) {
    x += blockIdx.x * 6656;
    out += blockIdx.x * 6656;
    int i = threadIdx.x;
    float sum = 0, a[26];
    __shared__ float sums[8];
#pragma unroll
    for (int t = 0; t < 26; t++) {
        a[t] = float(x[i + 256 * t]);
        sum += a[t] * a[t];
    }
    sum = warp_sum(sum);
    if (!(i & 31))
        sums[i >> 5] = sum;
    __syncthreads();
    float total = warp_sum((i & 31) < 8 ? sums[i & 31] : 0.f);
    float inv = rsqrtf(total / 6656.f + eps);
#pragma unroll
    for (int t = 0; t < 26; t++) {
        int j = i + t * 256;
        float weight = w ? float(w[j]) + centered : 1.f;
        bf y = bf(a[t] * inv * weight);
        out[j] = residual ? out[j] + y : y;
    }
}
// Pipeline U keys per warp, keeping the original online softmax reduction order.
// Draft queries can see the entire proposal block, target queries are causal.
template <int U, bool DRAFT>
__device__ __forceinline__ void att(const bf *__restrict__ q, const bf *__restrict__ keys,
                                    const bf *__restrict__ values, const bf *gate, bf *out, int pos,
                                    int capacity, int window, int main_rows = 0, int branch = 0) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int h = blockIdx.x, row = blockIdx.y;
    int skip = row >= main_rows ? main_rows - branch : 0;
    int end = pos + (DRAFT ? gridDim.y : row + 1 - skip);
    int start = window ? max(0, pos + row + 1 - skip - window) : 0;
    int qi = (row * 32 + h) * 128 + lane;
    float mx = -INFINITY, den = 0, acc[4] = {}, query[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        query[i] = float(q[qi + i * 32]);
    int base = start + warp;
    if (base >= capacity)
        base %= capacity;
    int head = (h / (DRAFT ? 4 : 16)) * 128 + lane;
    for (int t = start + warp; t < end; t += 8 * U) {
        float score[U];
        bf v[U][4];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int idx = base + u * 8;
            // Map the alternate history past the main path's rejected siblings.
            if (skip && t + u * 8 >= pos + branch)
                idx += skip;
            if (idx >= capacity)
                idx -= capacity;
            if (t + u * 8 >= end)
                idx = 0;
            int off = idx * (DRAFT ? 1024 : 256) + head;
            float dot = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                dot += query[i] * float(keys[off + i * 32]);
                v[u][i] = values[off + i * 32];
            }
            score[u] = warp_sum(dot) * 0.08838834765f;
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (t + u * 8 >= end)
                break;
            float next = fmaxf(mx, score[u]), alpha = expf(mx - next), beta = expf(score[u] - next);
            den = den * alpha + beta;
#pragma unroll
            for (int i = 0; i < 4; i++)
                acc[i] = acc[i] * alpha + beta * float(v[u][i]);
            mx = next;
        }
        base += 8 * U;
        if (base >= capacity)
            base -= capacity;
    }
    __shared__ float maxima[8], sums[8], partial[8][128];
    if (!lane) {
        maxima[warp] = mx;
        sums[warp] = den;
    }
    for (int i = 0; i < 4; i++)
        partial[warp][lane + i * 32] = acc[i];
    __syncthreads();
    int d = threadIdx.x;
    if (d >= 128)
        return;
    float top = maxima[0], sum = 0, val = 0;
    for (int w = 1; w < 8; w++)
        top = fmaxf(top, maxima[w]);
    for (int w = 0; w < 8; w++) {
        float factor = expf(maxima[w] - top);
        sum += factor * sums[w];
        val += factor * partial[w][d];
    }
    int j = (row * 32 + h) * 128 + d;
    out[j] = DRAFT ? bf(val / sum) : bf(val / sum) * bf(1.f / (1.f + expf(-float(gate[j]))));
}
#define ATT(N, U, D)                                                                               \
    extern "C" __global__ void N(const bf *q, const bf *k, const bf *v, const bf *g, bf *y, int p, \
                                 int c, int w) {                                                   \
        att<U, D>(q, k, v, g, y, p, c, w);                                                         \
    }
ATT(fast_att, 8, false)
ATT(draft_att, 4, true)
extern "C" __global__ void tree_att(const bf *q, const bf *k, const bf *v, const bf *g, bf *y,
                                    int p, int c, int w, int main_rows, int branch) {
    att<8, false>(q, k, v, g, y, p, c, w, main_rows, branch);
}

extern "C" __global__ void winners(const float *logits, int *out, int n) {
    int j = threadIdx.x;
    __shared__ float vals[1024];
    __shared__ int ids[1024];
    logits += blockIdx.x * n;
    float best = -INFINITY;
    int id = 0;
    for (int i = j; i < n; i += 1024)
        if (logits[i] > best) {
            best = logits[i];
            id = i;
        }
    vals[j] = best;
    ids[j] = id;
    for (int d = 512; d; d /= 2) {
        __syncthreads();
        if (j < d && (vals[j + d] > vals[j] || (vals[j + d] == vals[j] && ids[j + d] < ids[j]))) {
            vals[j] = vals[j + d];
            ids[j] = ids[j + d];
        }
    }
    if (!j)
        out[blockIdx.x] = ids[0];
}
extern "C" __global__ void draft_logits(const bf *head, float *out, int n) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < n) {
        // Make non-finite rows visible to the selector's top-16 validation.
        float value = float(head[j]);
        out[j] = isfinite(value) ? value : INFINITY;
    }
}
