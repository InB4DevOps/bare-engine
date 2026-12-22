// BARE FAST decode projections: T Tensor Core tiles of 16 rows per warp, for plain decode,
// speculative verification and drafting alike. One pass over the weights serves all T tiles.
// An MMA never mixes output rows, and missing rows are zero, so a row has the same bits at
// every width and in every tile. The operand formats are those of
// muse_glimmer_fast.cuh. ExecMode::Exact never launches these kernels.

namespace mg_step {
constexpr int ROWS = 16;

// Two stages of 256 inputs: 16 T tokens and 128 output channels. Swizzled tiles need 1 KiB
// alignment, so the arrays are not interleaved.
template <int T>
struct Stage {
    uint4 a[2][T * ROWS][8];
    uint4 b[2][128][8];
    uint4 sb[2][128];
    uint4 sa[2][T * ROWS];
};

// 128 channels, or 64 each of gate and up. Four warps multiply 16 T tokens x 4 channel tiles
// and the fifth feeds them with TMA.
template <bool Fused, int T>
__device__ __forceinline__ void mlp(const mg_fast::Maps *maps, const float *g, const float *ug,
                                    bf *out, int k, int n, int rows) {
    using namespace mg_fast;
    constexpr int channels = Fused ? 64 : 128;
    auto &s = *reinterpret_cast<mg_step::Stage<T> *>(storage);
    __shared__ uint64_t ready[2], empty[2];
    const int col = blockIdx.x * channels, stripes = k / 256;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!threadIdx.x) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            bar_init(&ready[i], 1);
            bar_init(&empty[i], 4);
        }
        proxy_fence();
    }
    __syncthreads();
    if (warp == 4) {
        if (lane)
            return;
#pragma unroll 1
        for (int i = 0; i < stripes; i++) {
            const int z = i % 2;
            uint64_t *bar = &ready[z];
            if (i >= 2)
                bar_wait(&empty[z], i / 2 - 1 & 1);
            bar_expect(bar, sizeof(mg_step::Stage<T>) / 2);
            tile_load(s.a[z], &maps->x, i * 128, 0, bar);
            tile_load(s.sa[z], &maps->xs, i * 16, 0, bar);
            tile_load(s.b[z], &maps->w, i * 128, col, bar);
            tile_load(s.sb[z], &maps->ws, i * 16, col, bar);
            if constexpr (Fused) {
                tile_load(s.b[z] + channels, &maps->up, i * 128, col, bar);
                tile_load(s.sb[z] + channels, &maps->us, i * 16, col, bar);
            }
        }
        return;
    }
    const int channel = warp * (channels / 4);
    float acc[T][4][4] = {};
#pragma unroll 1
    for (int i = 0; i < stripes; i++) {
        const int z = i % 2;
        bar_wait(&ready[z], i / 2 & 1);
        uint32_t b[4][4][2];
        uint4 sb[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            // Fused tiles alternate gate and up.
            int base = channel + (Fused ? c / 2 * 8 + c % 2 * channels : c * 8);
            sb[c] = s.sb[z][base + lane / 4];
#pragma unroll
            for (int j = 0; j < 4; j++)
                load2(b[c][j], &s.b[z][base + lane % 8][(2 * j + lane / 8 % 2) ^ (lane % 8)]);
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            const uint4 sa = s.sa[z][t * ROWS + lane / 4 + lane % 2 * 8];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t a[4];
                load4(a, &s.a[z][t * ROWS + lane % 16][(2 * j + lane / 16) ^ (lane % 8)]);
#pragma unroll
                for (int c = 0; c < 4; c++)
                    nq_mma_nvfp4(acc[t][c], a, b[c][j][0], b[c][j][1], word(sa, j),
                                 word(sb[c], j));
            }
        }
        proxy_fence();
        __syncwarp();
        if (!lane)
            bar_arrive(&empty[z]);
    }
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
        for (int c = 0; c < (Fused ? 2 : 4); c++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int row = t * ROWS + lane / 4 + j / 2 * 8;
                int ch = col + channel + c * 8 + lane % 4 * 2 + j % 2;
                bf v = bf(acc[t][Fused ? 2 * c : c][j] * g[0]);
                if constexpr (Fused) {
                    // The same epilogue as mg_swiglu.
                    float x = float(v);
                    v = bf(x / (1.f + expf(-x))) * bf(acc[t][2 * c + 1][j] * ug[0]);
                }
                if (row < rows)
                    out[size_t(row) * n + ch] = v;
            }
}
} // namespace mg_step

#define STEP_MLP(suffix, T)                                                                      \
    extern "C" __global__ __launch_bounds__(160) void step_gate_up##suffix(                      \
        const __grid_constant__ mg_fast::Maps maps, const float *g, const float *ug, bf *out,    \
        int k, int n, int rows) {                                                                \
        mg_step::mlp<true, T>(&maps, g, ug, out, k, n, rows);                                    \
    }                                                                                            \
    extern "C" __global__ __launch_bounds__(160) void step_down##suffix(                         \
        const __grid_constant__ mg_fast::Maps maps, const float *g, const float *ug, bf *out,    \
        int k, int n, int rows) {                                                                \
        mg_step::mlp<false, T>(&maps, g, ug, out, k, n, rows);                                   \
    }
STEP_MLP(, 1)
STEP_MLP(_t2, 2)
STEP_MLP(_t3, 3)
STEP_MLP(_t4, 4)
#undef STEP_MLP

// BF16 activations x NVFP4 weights, as `fused` but on Tensor Cores: 16 rows x 16 channels per
// warp. The order of the inputs is free, so a lane's four inputs of each MMA come from one
// 16-input block, and its four blocks of a 256-input stripe are adjacent. Weights then go from
// DRAM to registers with vector loads. Prefetch just one stripe to limit register pressure.
extern "C" __global__ __launch_bounds__(128) void step_fused(const bf *__restrict__ x,
                                                             const __grid_constant__ Segments m,
                                                             int k, int rows, int n) {
    constexpr int C = 2; // 8-channel tiles
    const int lane = threadIdx.x % 32, sub = lane % 4, r = lane / 4;
    const int first = blockIdx.x * 64 + threadIdx.x / 32 * 8 * C;
    const uint4 *w[C];
    const unsigned *sc[C];
#pragma unroll
    for (int t = 0; t < C; t++) {
        // The last block may be partial. Its spare tiles read valid rows.
        int c = (first + t * 8 < n ? first + t * 8 : n - 8) + r;
        size_t at = size_t(c < m.split ? c : c + m.gap) * (k / 16) + sub * 4;
        w[t] = reinterpret_cast<const uint4 *>(m.w + at);
        sc[t] = reinterpret_cast<const unsigned *>(m.sc + at);
    }
    if (first >= n)
        return;
    auto a0 = reinterpret_cast<const uint4 *>(x + r * k) + sub * 8;
    auto a1 = reinterpret_cast<const uint4 *>(x + (r + 8) * k) + sub * 8;
    const bool has0 = r < rows, has1 = r + 8 < rows;
    float acc[C][4] = {};
    uint4 wv[C][2];
    unsigned scales[C];
    auto fetch = [&](int i) {
#pragma unroll
        for (int t = 0; t < C; t++) {
            wv[t][0] = __ldcs(w[t] + i * 8);
            wv[t][1] = __ldcs(w[t] + i * 8 + 1);
            scales[t] = __ldcs(sc[t] + i * 4);
        }
    };
    if (k >= 256)
        fetch(0);
#pragma unroll 1
    for (int i = 0; i < k / 256; i++) {
        uint4 v[C][2];
        unsigned sv[C];
#pragma unroll
        for (int t = 0; t < C; t++) {
            v[t][0] = wv[t][0];
            v[t][1] = wv[t][1];
            sv[t] = scales[t];
        }
        if (i + 1 < k / 256)
            fetch(i + 1);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            uint4 lo[2], hi[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                lo[h] = hi[h] = make_uint4(0, 0, 0, 0);
                if (has0)
                    lo[h] = a0[i * 32 + u * 2 + h];
                if (has1)
                    hi[h] = a1[i * 32 + u * 2 + h];
            }
#pragma unroll
            for (int t = 0; t < C; t++) {
                const float scale = scale_e4m3(sv[t] >> 8 * u & 255);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    unsigned p[2];
                    unpack_fp4(mg_fast::word(v[t][u / 2], u % 2 * 2 + j / 2) >> j % 2 * 16, p[0],
                               p[1]);
#pragma unroll
                    for (int h = 0; h < 2; h++)
                        p[h] = mg_fast::scale_pair(p[h], scale);
                    const uint4 v0 = lo[j / 2], v1 = hi[j / 2];
                    const int at = j % 2 * 2;
                    const uint32_t a[4] = {mg_fast::word(v0, at), mg_fast::word(v1, at),
                                           mg_fast::word(v0, at + 1), mg_fast::word(v1, at + 1)};
                    mg_fast::mma_bf16(acc[t], a, p[0], p[1]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < C; t++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int row = r + j / 2 * 8, ch = first + t * 8 + sub * 2 + j % 2, seg = 0, begin = 0;
            if (row >= rows || ch >= n)
                continue;
            while (ch >= m.end[seg])
                begin = m.end[seg++];
            m.out[seg][size_t(row) * (m.end[seg] - begin) + ch - begin] =
                bf(acc[t][j] * m.g[seg]);
        }
}

namespace mg_step {
// Two stages of 256 BF16 inputs. Each 128-byte column of a stage is one swizzled tile.
template <int T>
struct Activations {
    uint4 a[2][4][T * ROWS][8];
};

// `step_fused` for 16 T rows. The last warp stages the activations once per block with TMA, and
// each of the others multiplies them by 32 channels, whose weights go from DRAM to registers.
// Lanes take the same inputs in the same order as in `step_fused`, so the sums have the same
// bits. The swizzle also spreads the 32 lanes of a load over all shared memory banks.
template <int T>
__device__ __forceinline__ void fused(const CUtensorMap *input, const Segments &m, int k,
                                      int rows, int n) {
    using namespace mg_fast;
    constexpr int C = 4; // 8-channel tiles
    auto &s = *reinterpret_cast<Activations<T> *>(storage);
    __shared__ uint64_t ready[2], empty[2];
    const int workers = blockDim.x / 32 - 1, stripes = k / 256;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, sub = lane % 4, r = lane / 4;
    if (!threadIdx.x) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            bar_init(&ready[i], 1);
            bar_init(&empty[i], workers);
        }
        proxy_fence();
    }
    __syncthreads();
    if (warp == workers) {
        if (lane)
            return;
#pragma unroll 1
        for (int i = 0; i < stripes; i++) {
            const int z = i % 2;
            if (i >= 2)
                bar_wait(&empty[z], i / 2 - 1 & 1);
            bar_expect(&ready[z], sizeof(s.a[z]));
#pragma unroll
            for (int q = 0; q < 4; q++)
                tile_load(s.a[z][q], input, i * 512 + q * 128, 0, &ready[z]);
        }
        return;
    }
    const int first = (blockIdx.x * workers + warp) * 8 * C;
    const uint4 *w[C];
    const unsigned *sc[C];
#pragma unroll
    for (int c = 0; c < C; c++) {
        // The last block may be partial. Its spare tiles read valid rows.
        int ch = (first + c * 8 < n ? first + c * 8 : n - 8) + r;
        size_t at = size_t(ch < m.split ? ch : ch + m.gap) * (k / 16) + sub * 4;
        w[c] = reinterpret_cast<const uint4 *>(m.w + at);
        sc[c] = reinterpret_cast<const unsigned *>(m.sc + at);
    }
    float acc[T][C][4] = {};
    uint4 wv[C][2];
    unsigned scales[C];
    auto fetch = [&](int i) {
#pragma unroll
        for (int c = 0; c < C; c++) {
            wv[c][0] = __ldcs(w[c] + i * 8);
            wv[c][1] = __ldcs(w[c] + i * 8 + 1);
            scales[c] = __ldcs(sc[c] + i * 4);
        }
    };
    fetch(0);
#pragma unroll 1
    for (int i = 0; i < stripes; i++) {
        const int z = i % 2;
        uint4 v[C][2];
        unsigned sv[C];
#pragma unroll
        for (int c = 0; c < C; c++) {
            v[c][0] = wv[c][0];
            v[c][1] = wv[c][1];
            sv[c] = scales[c];
        }
        if (i + 1 < stripes)
            fetch(i + 1);
        bar_wait(&ready[z], i / 2 & 1);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            unsigned p[C][4][2];
#pragma unroll
            for (int c = 0; c < C; c++) {
                const float scale = scale_e4m3(sv[c] >> 8 * u & 255);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    unpack_fp4(word(v[c][u / 2], u % 2 * 2 + j / 2) >> j % 2 * 16, p[c][j][0],
                               p[c][j][1]);
#pragma unroll
                    for (int h = 0; h < 2; h++)
                        p[c][j][h] = scale_pair(p[c][j][h], scale);
                }
            }
#pragma unroll
            for (int t = 0; t < T; t++) {
                uint4 lo[2], hi[2];
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    lo[h] = s.a[z][sub][t * ROWS + r][(u * 2 + h) ^ r];
                    hi[h] = s.a[z][sub][t * ROWS + r + 8][(u * 2 + h) ^ r];
                }
#pragma unroll
                for (int c = 0; c < C; c++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint4 v0 = lo[j / 2], v1 = hi[j / 2];
                        const int at = j % 2 * 2;
                        const uint32_t a[4] = {word(v0, at), word(v1, at), word(v0, at + 1),
                                               word(v1, at + 1)};
                        mma_bf16(acc[t][c], a, p[c][j][0], p[c][j][1]);
                    }
            }
        }
        proxy_fence();
        __syncwarp();
        if (!lane)
            bar_arrive(&empty[z]);
    }
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
        for (int c = 0; c < C; c++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int row = t * ROWS + r + j / 2 * 8, ch = first + c * 8 + sub * 2 + j % 2;
                int seg = 0, begin = 0;
                if (row >= rows || ch >= n)
                    continue;
                while (ch >= m.end[seg])
                    begin = m.end[seg++];
                m.out[seg][size_t(row) * (m.end[seg] - begin) + ch - begin] =
                    bf(acc[t][c][j] * m.g[seg]);
            }
}
} // namespace mg_step

// The host picks the number of warps.
#define STEP_FUSED_WIDE(T)                                                                       \
    extern "C" __global__ __launch_bounds__(256) void step_fused_wide_t##T(                      \
        const __grid_constant__ CUtensorMap x, const __grid_constant__ Segments m, int k,        \
        int rows, int n) {                                                                       \
        mg_step::fused<T>(&x, m, k, rows, n);                                                    \
    }
STEP_FUSED_WIDE(2)
STEP_FUSED_WIDE(3)
STEP_FUSED_WIDE(4)
#undef STEP_FUSED_WIDE
