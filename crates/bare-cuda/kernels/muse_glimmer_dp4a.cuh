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
// Row r multiplies activations x[r * 2 >= R]; gate and up normally share one input.
template <int M, int R, int U>
__device__ __forceinline__ void dot4(const void *const (&x)[2], const uint2 *const (&w)[R],
                                     const __nv_fp8_e4m3 *const (&sc)[R], int k,
                                     float (&acc)[R][M]) {
    int lane = threadIdx.x & 31, stride = k / 16;
    const int4 *xx = (const int4 *)x[0], *yy = (const int4 *)x[1];
    const float *xs = (const float *)(xx + M * stride), *ys = (const float *)(yy + M * stride);
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < M; t++)
            acc[r][t] = 0;
#pragma unroll U
    for (int i = lane; i < stride; i += 32) {
        uint2 wv[R];
        float scale[R];
        int a[R][4];
#pragma unroll
        for (int r = 0; r < R; r++) {
            wv[r] = __ldcs(w[r] + i);
            scale[r] = float(sc[r][i]);
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            a[r][0] = unpack4(wv[r].x);
            a[r][1] = unpack4(wv[r].x >> 16);
            a[r][2] = unpack4(wv[r].y);
            a[r][3] = unpack4(wv[r].y >> 16);
        }
#pragma unroll
        for (int t = 0; t < M; t++) {
            int4 v = xx[t * stride + i];
            float f = xs[t * stride + i];
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (r * 2 == R && xx != yy) {
                    v = yy[t * stride + i];
                    f = ys[t * stride + i];
                }
                int s = __dp4a(a[r][3], v.w,
                               __dp4a(a[r][2], v.z, __dp4a(a[r][1], v.y, __dp4a(a[r][0], v.x, 0))));
                acc[r][t] += float(s) * (scale[r] * f);
            }
        }
    }
}
// Eight output channels per block, as in `proj`.
template <int M>
__device__ __forceinline__ void intdot(const bf *__restrict__ x, const uint2 *__restrict__ w,
                                       const __nv_fp8_e4m3 *__restrict__ sc, const float *g, int k,
                                       int n, bf *out) {
    constexpr int R = channels<M>;
    int c = blockIdx.x * 8 + threadIdx.x / 32 * R;
    const void *xx[2] = {x, x};
    const uint2 *ww[R];
    const __nv_fp8_e4m3 *ss[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        ww[r] = w + (c + r) * (k / 16);
        ss[r] = sc + (c + r) * (k / 16);
    }
    float acc[R][M];
    dot4<M, R, M == 1 ? 4 : 1>(xx, ww, ss, k, acc);
    reduce_dot(acc);
    if (threadIdx.x & 31)
        return;
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < M; t++)
            out[t * n + c + r] = bf(acc[r][t] * g[0]);
}
#define DP(M)                                                                                      \
    extern "C" __global__ void dp##M(const bf *x, const uint2 *w, const __nv_fp8_e4m3 *sc,         \
                                     const float *g, int k, int n, bf *out) {                      \
        intdot<M>(x, w, sc, g, k, n, out);                                                         \
    }
DP(1) DP(2) DP(3) DP(4) DP(5) DP(6) DP(7) DP(8)
DP(9) DP(10) DP(11) DP(12) DP(13) DP(14) DP(15)

struct GateUp {
    const void *x[2];
    const uint2 *w[2];
    const __nv_fp8_e4m3 *sc[2];
    float g[2];
    int k, n;
    bf *out;
};
// Gate, up and SwiGLU. A warp owns R / 2 channels of both. Launch with 128 threads.
template <int M>
__device__ __forceinline__ void gate_up(const GateUp &m) {
    constexpr int R = M <= 12 ? 2 : 4;
    int c = (blockIdx.x * 4 + threadIdx.x / 32) * (R / 2), stride = m.k / 16;
    const uint2 *ww[R];
    const __nv_fp8_e4m3 *ss[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        int side = r * 2 / R, row = (c + r % (R / 2)) * stride;
        ww[r] = m.w[side] + row;
        ss[r] = m.sc[side] + row;
    }
    float acc[R][M];
    dot4<M, R, M == 1 ? 4 : 1>(m.x, ww, ss, m.k, acc);
    if constexpr (M == 16) {
        swiglu16(acc, m.g[0], m.g[1], m.n, m.out + c);
    } else {
        reduce_dot(acc);
        if (threadIdx.x & 31)
            return;
#pragma unroll
        for (int r = 0; r < R / 2; r++)
#pragma unroll
            for (int t = 0; t < M; t++) {
                float a = float(bf(acc[r][t] * m.g[0]));
                m.out[t * m.n + c + r] =
                    bf(a / (1.f + expf(-a))) * bf(acc[R / 2 + r][t] * m.g[1]);
            }
    }
}
#define GATE_UP(M)                                                                                 \
    extern "C" __global__ void gate_up##M(GateUp m) {                                              \
        gate_up<M>(m);                                                                             \
    }
GATE_UP(1) GATE_UP(2) GATE_UP(3) GATE_UP(4) GATE_UP(5) GATE_UP(6) GATE_UP(7) GATE_UP(8)
GATE_UP(9) GATE_UP(10) GATE_UP(11) GATE_UP(12) GATE_UP(13) GATE_UP(14) GATE_UP(15) GATE_UP(16)
