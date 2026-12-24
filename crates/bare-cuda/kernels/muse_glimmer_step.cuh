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
template <bool Fused, int T, bool Striped = false, bool Six = false>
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
            bar_expect(bar, sizeof(mg_step::Stage<T>) / 2 - (Six ? scale_padding : 0));
            tile_load(s.a[z], &maps->x, i * 128, 0, bar);
            tile_load(s.sa[z], &maps->xs, i * 16, 0, bar);
            load_weights<Fused, Striped, Six>(s.b[z], s.sb[z], maps, i, col, stripes, bar);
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
            sb[c] = tile_scales<Six, channels>(s.sb[z], base + lane / 4);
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

namespace mg_step {
// Two stages of 256 BF16 inputs. Each 128-byte column of a stage is one swizzled tile.
template <int T>
struct Activations {
    uint4 a[2][4][T * ROWS][8];
};

// BF16 activations x NVFP4 weights, as `fused` but on Tensor Cores, for 16 T rows. The last warp
// stages the activations once per block with TMA, and each of the others multiplies them by 32
// channels. The order of the inputs is free, so a lane's four inputs of each MMA come from one
// 16-input block, and its four blocks of a 256-input stripe are adjacent. Weights then go from
// DRAM to registers with vector loads. Prefetch just one stripe to limit register pressure.
// The swizzle also spreads the 32 lanes of a load over all shared memory banks.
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
        size_t at = m.stripes.row(ch < m.split ? ch : ch + m.gap, k) + sub * 4;
        w[c] = reinterpret_cast<const uint4 *>(m.w + at);
        sc[c] = reinterpret_cast<const unsigned *>(m.sc + at);
    }
    float acc[T][C][4] = {};
    uint4 wv[C][2];
    unsigned scales[C];
    const int step = m.stripes.step();
    auto fetch = [&](int i) {
#pragma unroll
        for (int c = 0; c < C; c++) {
            wv[c][0] = __ldcs(w[c] + i * (step / 2));
            wv[c][1] = __ldcs(w[c] + i * (step / 2) + 1);
            scales[c] = __ldcs(sc[c] + i * (step / 4));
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
            // Four sums take turns, since an MMA waits for the last one on the same sum.
#pragma unroll
            for (int t = 0; t < T; t++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint4 v0 = s.a[z][sub][t * ROWS + r][(u * 2 + j / 2) ^ r];
                    const uint4 v1 = s.a[z][sub][t * ROWS + r + 8][(u * 2 + j / 2) ^ r];
                    const int at = j % 2 * 2;
                    const uint32_t a[4] = {word(v0, at), word(v1, at), word(v0, at + 1),
                                           word(v1, at + 1)};
#pragma unroll
                    for (int c = 0; c < C; c++)
                        mma_bf16(acc[t][c], a, p[c][j][0], p[c][j][1]);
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
    extern "C" __global__ __launch_bounds__(256) void step_fused_t##T(                           \
        const __grid_constant__ CUtensorMap x, const __grid_constant__ Segments m, int k,        \
        int rows, int n) {                                                                       \
        mg_step::fused<T>(&x, m, k, rows, n);                                                    \
    }
STEP_FUSED_WIDE(1)
STEP_FUSED_WIDE(2)
STEP_FUSED_WIDE(3)
STEP_FUSED_WIDE(4)
#undef STEP_FUSED_WIDE
