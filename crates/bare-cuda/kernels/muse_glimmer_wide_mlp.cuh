// EXACT striped prefill. Reuse the TMA and ldmatrix helpers defined later
// in muse_glimmer_fast.cuh; all arithmetic here is wide_mma's.
#include <cuda.h>
namespace mg_fast {
__device__ __forceinline__ void tile_load(void *, const CUtensorMap *, int, int, uint64_t *);
__device__ __forceinline__ void load4(uint32_t (&)[4], const uint4 *);
}

namespace mg_wide_mlp {
constexpr int S = 4;
struct Stage {
    uint4 x[8][64];    // [64-input chunk][two 16-token slices]
    uint4 w[2][32][8]; // [256-input stripe][channel][swizzled 16-byte word]
    unsigned xs[8][32];
    uint4 sc[2][32];
};
static_assert(sizeof(Stage) == 18432);
struct Maps {
    CUtensorMap w, sc, xs;
};

// 32 tokens x 32 channels. Two warps share each 16x8 tile, splitting
// the 32 lane chains into even and odd chunks of four. This lets us read
// whole physical weight stripes while keeping just 64 accumulators per lane.
template <int K, int Group, bool Six>
__device__ __forceinline__ void project(const uint4 *x, const Maps *maps, const float *g, int n, bf *y) {
    constexpr int stripes = K / 512;
    auto stage = reinterpret_cast<Stage *>(storage);
    __shared__ uint64_t ready[S], empty[S];
    __shared__ float4 partial[4][256];
    const int tid = threadIdx.x, lane = tid % 32, pair = tid / 64, part = tid / 32 % 2;
    const int token = blockIdx.x * 32, channel = blockIdx.y * 32;
    if (!tid) {
#pragma unroll
        for (int i = 0; i < S; i++) {
            bar_init(&ready[i], 1);
            bar_init(&empty[i], 512);
        }
        proxy_fence();
    }
    __syncthreads();
    if (tid >= 512) {
        if (lane)
            return;
        x += size_t(token) * (K / 8);
        int start = channel / Group * (2 * stripes * Group) + channel % Group;
#pragma unroll 1
        for (int b = 0; b < stripes; b++) {
            int slot = b % S;
            auto &s = stage[slot];
            auto bar = &ready[slot];
            if (b >= S)
                bar_wait(&empty[slot], (b / S - 1) & 1);
            // Six-bit scales occupy three 128-byte planes per half.
            bar_expect(bar, sizeof(Stage) - (Six ? 256 : 0));
            mg_fast::tile_load(s.xs, &maps->xs, b * 128, token * 8, bar);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int idx = start + (2 * b + h) * Group;
                mg_fast::tile_load(s.w[h], &maps->w, 0, idx, bar);
                mg_fast::tile_load(s.sc[h], &maps->sc, Six ? 4 * (channel % Group) : 0,
                                   Six ? 3 * (idx / Group) : idx / 8, bar);
                // pack_mma32 stores each chunk's chain contiguously.
#pragma unroll
                for (int z = h * 4; z < h * 4 + 4; z++)
                    bulk_copy(s.x[z], x + (z * stripes + b) * 64, 1024, bar);
            }
        }
        return;
    }
    int slice = pair / 4, first = pair % 4 * 8, i = lane / 4;
    float acc[2][2][4][4] = {};
#pragma unroll 1
    for (int b = 0; b < stripes; b++) {
        int slot = b % S;
        bar_wait(&ready[slot], b / S & 1);
        const auto &s = stage[slot];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            // One x4 load gathers both chunks (0 and 2, or 1 and 3).
            uint32_t v[4];
            int row = lane % 8, word = 2 * part + lane / 8 % 2 + lane / 16 * 4;
            mg_fast::load4(v, &s.w[h][first + row][word ^ row]);
            uint4 sw = tile_scales<Six, 32>(s.sc[h], first + i);
#pragma unroll
            for (int l = 0; l < 2; l++) {
                int z = h * 4 + 2 * l + part;
                uint4 a = s.x[z][slice * 32 + lane];
                unsigned sa = s.xs[z][slice * 16 + i + lane % 2 * 8];
                unsigned sb = l ? (part ? sw.w : sw.z) : (part ? sw.y : sw.x);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float d[4];
                    block_product(d, a, v[l * 2], v[l * 2 + 1], sa & (255u << (8 * q)), sb);
#pragma unroll
                    for (int t = 0; t < 4; t++)
                        acc[h][l][q][t] += d[t];
                }
            }
        }
        proxy_fence();
        bar_arrive(&empty[slot]);
    }
    // Chain index = 16*h + 8*l + 4*part + q. Reduce XOR distances
    // 16 and 8 locally, 4 via the partner warp, then 2 and 1 locally.
    int at = pair * 32 + lane;
    float sum[4][4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
#pragma unroll
        for (int t = 0; t < 4; t++)
            sum[q][t] = (acc[0][0][q][t] + acc[1][0][q][t]) + (acc[0][1][q][t] + acc[1][1][q][t]);
        if (part)
            partial[q][at] = make_float4(sum[q][0], sum[q][1], sum[q][2], sum[q][3]);
    }
    __syncthreads();
    if (part)
        return;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        float4 v = partial[q][at];
        sum[q][0] += v.x;
        sum[q][1] += v.y;
        sum[q][2] += v.z;
        sum[q][3] += v.w;
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
        float even = sum[0][t] + sum[2][t], odd = sum[1][t] + sum[3][t];
        int r = token + slice * 16 + i + t / 2 * 8, c = channel + first + lane % 4 * 2 + t % 2;
        y[size_t(r) * n + c] = bf((even + odd) * g[0]);
    }
}
} // namespace mg_wide_mlp

#define WIDE_STRIPE(name, k, group, six)                                                        \
    extern "C" __global__ __launch_bounds__(544) void name(                                    \
        const uint4 *x, const __grid_constant__ mg_wide_mlp::Maps maps, const float *g, int n,  \
        bf *y) {                                                                                \
        mg_wide_mlp::project<k, group, six>(x, &maps, g, n, y);                                  \
    }
WIDE_STRIPE(wide_stripe_gate_up, 6656, 64, false)
WIDE_STRIPE(wide_six_gate_up, 6656, 64, true)
WIDE_STRIPE(wide_stripe_down, 19968, 128, false)
WIDE_STRIPE(wide_six_down, 19968, 128, true)
#undef WIDE_STRIPE
