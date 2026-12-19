// One FP4 E2M1 value times two is an integer in [-12,12]. The two E4M3
// factors are shared across each group of 16. Even in the worst case the
// exact scaled group sum needs <=20 significant bits (2304 * 15 * 15).
// Preserve the original across-group accumulation and XOR reduction.
extern "C" __global__ void pack_int(const bf *x, bf *dst, int n, float global) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float a = float(x[j]), mx = fabsf(a);
    for (int d = 8; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d, 16));
    float sc = float(__nv_fp8_e4m3(fmaxf(mx / (6.f * global), 1.f / 512.f)));
    reinterpret_cast<signed char *>(dst)[j] = int(float(__nv_fp4_e2m1(a / (sc * global))) * 2.f);
    if (!(j & 15))
        reinterpret_cast<float *>((char *)dst + n)[j / 16] = sc * .25f;
}
__device__ __forceinline__ int unpack4(unsigned w) {
    unsigned plus = __byte_perm(0x03020100, 0x0c080604, w);
    unsigned minus = __byte_perm(0xfdfeff00, 0xf4f8fafc, w);
    unsigned signs = __byte_perm(0, 0xffffffff, (w >> 1) & 0x4444);
    return (signs & minus) | (~signs & plus);
}
template <int M>
__device__ __forceinline__ void intdot(const bf *__restrict__ x, const uint2 *__restrict__ w,
                                       const __nv_fp8_e4m3 *__restrict__ sc, const float *g, int k,
                                       int n, bf *out) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int stride = k / 16;
    const int4 *xx = (const int4 *)x;
    const float *xs = (const float *)(xx + M * stride);
    w += r * stride;
    sc += r * stride;
    float acc[M] = {};
#pragma unroll 2
    for (int i = lane; i < stride; i += 32) {
        uint2 wv = __ldcs(w + i);
        float scale = float(sc[i]);
        int a = unpack4(wv.x), b = unpack4(wv.x >> 16), c = unpack4(wv.y), d = unpack4(wv.y >> 16);
#pragma unroll
        for (int t = 0; t < M; t++) {
            int4 v = xx[t * stride + i];
            int s = __dp4a(d, v.w, __dp4a(c, v.z, __dp4a(b, v.y, __dp4a(a, v.x, 0))));
            acc[t] += float(s) * (scale * xs[t * stride + i]);
        }
    }
#pragma unroll
    for (int t = 0; t < M; t++) {
        float s = warp_sum(acc[t]);
        if (lane == 0)
            out[t * n + r] = bf(s * g[0]);
    }
}
#define DP(M)                                                                                      \
    extern "C" __global__ void dp##M(const bf *x, const uint2 *w, const __nv_fp8_e4m3 *sc,         \
                                     const float *g, int k, int n, bf *out) {                      \
        intdot<M>(x, w, sc, g, k, n, out);                                                         \
    }
DP(1) DP(2) DP(3) DP(4) DP(5) DP(6) DP(7) DP(8)
