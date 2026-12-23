// BARE FAST prefill projections. The formats match EXACT (FP4 E2M1 operands,
// E4M3 block scales, BF16 activations, FP32 accumulators), but Tensor Cores add
// the terms in another order. ExecMode::Exact never launches these kernels.
#include <cuda.h>

#include "nvfp4_mma.cuh"

namespace mg_fast {
// E2M1 times E4M3 fits exactly in BF16. Scale both packed weights together
// before the BF16 MMA, leaving its FP32 accumulation order unchanged.
__device__ __forceinline__ unsigned scale_pair(unsigned bits, float scale) {
    unsigned pair = __float_as_uint(scale) >> 16;
    pair |= pair << 16;
    unsigned result;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(bits), "r"(pair));
    return result;
}

struct Maps {
    CUtensorMap x, xs, w, ws, up, us;
};
// 256 inputs of 128 tokens and 128 output channels.
struct Stage {
    uint4 a[128][8];
    uint4 b[128][8];
    uint4 sb[128];
    uint4 sa[128];
};
// With six-bit scales the final 512 bytes of sb are padding. Keep the
// stride a multiple of the 1 KiB TMA swizzle period, but only count
// transferred bytes at the barrier.
constexpr int scale_padding = 128 * 4;
static_assert(sizeof(Stage) == 36864 && sizeof(Stage) - scale_padding == 36352);

__device__ __forceinline__ void tile_load(void *dst, const CUtensorMap *map, int x, int y,
                                          uint64_t *bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(smem(dst)),
                 "l"(map), "r"(x), "r"(y), "r"(smem(bar))
                 : "memory");
}
__device__ __forceinline__ uint32_t word(uint4 v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}
// Rows of the 8x8 blocks of 16-bit elements at 128-byte XOR-swizzled rows.
__device__ __forceinline__ void load4(uint32_t (&a)[4], const uint4 *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem(p))
                 : "memory");
}
__device__ __forceinline__ void load2(uint32_t (&b)[2], const uint4 *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(smem(p))
                 : "memory");
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool Fused, bool Striped, bool Six>
__device__ __forceinline__ void load_weights(uint4 (*b)[8], uint4 *sb, const Maps *maps, int i,
                                              int col, int stripes, uint64_t *bar) {
    constexpr int C = Fused ? 64 : 128;
    const int p = col * stripes + i * C;
    const int wx = Striped ? 0 : i * 128, wy = Striped ? p : col;
    const int sx = Striped ? 0 : i * 16, sy = Striped ? (Six ? p * 3 / 32 : p / 8) : col;
    tile_load(b, &maps->w, wx, wy, bar);
    tile_load(sb, &maps->ws, sx, sy, bar);
    if constexpr (Fused) {
        tile_load(b + C, &maps->up, wx, wy, bar);
        tile_load(sb + (Six ? C * 3 / 4 : C), &maps->us, sx, sy, bar);
    }
}

// 128 tokens x 128 channels, or 64 channels each of gate and up. One warp
// feeds two stages with TMA; eight warps multiply 64 tokens x 4 channel tiles.
template <bool Fused, bool Striped = false, bool Six = false, bool Pair = false>
__device__ __forceinline__ void mlp(const Maps *maps, const float *g, const float *ug, bf *out,
                                    int k, int n, int rows, bf *out2 = nullptr) {
    constexpr int channels = Fused ? 64 : 128;
    auto *stage = reinterpret_cast<Stage *>(storage);
    __shared__ uint64_t ready[2], empty[2];
    const int first = blockIdx.x * 128, col = blockIdx.y * channels;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, stripes = k / 256;
    if (!threadIdx.x) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            bar_init(&ready[i], 1);
            bar_init(&empty[i], 8);
        }
        proxy_fence();
    }
    __syncthreads();
    if (warp == 8) {
        if (lane)
            return;
#pragma unroll 1
        for (int i = 0; i < stripes; i++) {
            Stage &s = stage[i % 2];
            uint64_t *bar = &ready[i % 2];
            if (i >= 2)
                bar_wait(&empty[i % 2], i / 2 - 1 & 1);
            bar_expect(bar, sizeof(Stage) - (Six ? scale_padding : 0));
            tile_load(s.a, &maps->x, i * 128, first, bar);
            tile_load(s.sa, &maps->xs, i * 16, first, bar);
            load_weights<Fused, Striped, Six>(s.b, s.sb, maps, i, col, stripes, bar);
        }
        return;
    }
    const int token = warp / 4 * 64, channel = warp % 4 * (channels / 4);
    float acc[4][4][4] = {};
#pragma unroll 1
    for (int i = 0; i < stripes; i++) {
        const Stage &s = stage[i % 2];
        bar_wait(&ready[i % 2], i / 2 & 1);
        uint32_t b[4][4][2];
        uint4 sb[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            // Fused tiles alternate gate and up.
            int base = channel + (Fused ? c / 2 * 8 + c % 2 * channels : c * 8);
#pragma unroll
            for (int j = 0; j < 4; j++)
                load2(b[c][j], &s.b[base + lane % 8][(2 * j + lane / 8 % 2) ^ (lane % 8)]);
            sb[c] = tile_scales<Six, channels>(s.sb, base + lane / 4);
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const uint4 sa = s.sa[token + r * 16 + lane / 4 + lane % 2 * 8];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t a[4];
                load4(a, &s.a[token + 16 * r + lane % 16][(2 * j + lane / 16) ^ (lane % 8)]);
#pragma unroll
                for (int c = 0; c < 4; c++)
                    nq_mma_nvfp4(acc[r][c], a, b[c][j][0], b[c][j][1], word(sa, j), word(sb[c], j));
            }
        }
        proxy_fence();
        __syncwarp();
        if (!lane)
            bar_arrive(&empty[i % 2]);
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < (Fused ? 2 : 4); c++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int row = first + token + r * 16 + lane / 4 + j / 2 * 8;
                int ch = col + channel + c * 8 + lane % 4 * 2 + j % 2;
                if constexpr (Pair) {
                    // Two independent projections sharing one activation
                    // tile: write both outputs, no SwiGLU.
                    if (row < rows) {
                        out[size_t(row) * n + ch] = bf(acc[r][2 * c][j] * g[0]);
                        out2[size_t(row) * n + ch] = bf(acc[r][2 * c + 1][j] * ug[0]);
                    }
                } else {
                    bf v = bf(acc[r][Fused ? 2 * c : c][j] * g[0]);
                    if constexpr (Fused) {
                        // The same epilogue as mg_swiglu.
                        float a = float(v);
                        v = bf(a / (1.f + expf(-a))) * bf(acc[r][2 * c + 1][j] * ug[0]);
                    }
                    if (row < rows)
                        out[size_t(row) * n + ch] = v;
                }
            }
}

// Up to four projections that share one BF16 input, as a single launch.
struct Matrix {
    const uint2 *w;
    const uint8_t *sc;
    const float *g;
    bf *y;
};
struct Matrices {
    Matrix m[4];
};
struct BfStage {
    uint4 a[128][8];
    uint4 b[64][8];
};
}  // namespace mg_fast

extern "C" __global__ __launch_bounds__(288) void fast_gate_up(
    const __grid_constant__ mg_fast::Maps maps, const float *g, const float *ug, bf *out, int k,
    int n, int rows) {
    mg_fast::mlp<true>(&maps, g, ug, out, k, n, rows);
}
extern "C" __global__ __launch_bounds__(288) void fast_down(
    const __grid_constant__ mg_fast::Maps maps, const float *g, const float *ug, bf *out, int k,
    int n, int rows) {
    mg_fast::mlp<false>(&maps, g, ug, out, k, n, rows);
}
// Two independent projections (Q+gate, K+V) sharing one activation tile.
extern "C" __global__ __launch_bounds__(288) void fast_pair(
    const __grid_constant__ mg_fast::Maps maps, const float *g, const float *ug, bf *out, int k,
    int n, int rows, bf *out2) {
    mg_fast::mlp<true, false, false, true>(&maps, g, ug, out, k, n, rows, out2);
}

// The quantizer of pack_int, stored as packed nibbles then E4M3 scales.
extern "C" __global__ void pack_nvfp4(const bf *x, uint8_t *dst, int n, float global) {
    // One lane owns four adjacent values, four lanes share the block scale.
    int j = blockIdx.x * 64 + threadIdx.x;
    uint2 packed = reinterpret_cast<const uint2 *>(x)[j];
    auto unpack = [](unsigned v) {
        return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000));
    };
    float2 a = unpack(packed.x), b = unpack(packed.y);
    float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    for (int d = 2; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d, 4));
    __nv_fp8_e4m3 code = __nv_fp8_e4m3(fmaxf(mx / (6.f * global), 1.f / 512.f));
    float scale = float(code) * global;
    auto encode = [&](float2 v) {
        return __nv_fp4x2_e2m1(make_float2(v.x / scale, v.y / scale)).__x;
    };
    reinterpret_cast<uint16_t *>(dst)[j] = encode(a) | encode(b) << 8;
    if (!(j & 3))
        dst[n / 2 + j / 4] = code.__x;
}

// BF16 activations x NVFP4 weights. E2M1 * E4M3 has at most six significant
// bits, so the weights unpack to BF16 without loss. 128 tokens x 64 channels,
// 64 inputs per stage.
extern "C" __global__ __launch_bounds__(256) void fast_proj(
    const __grid_constant__ CUtensorMap input, const __grid_constant__ mg_fast::Matrices mats,
    int4 outputs, int k, int rows) {
    using namespace mg_fast;
    auto *stage = reinterpret_cast<BfStage *>(storage);
    __shared__ uint64_t ready[2];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first = blockIdx.x * 128;
    int col = blockIdx.y * 64, id = 0, n = outputs.x;
    if (col >= n) {
        col -= n, id = 1, n = outputs.y;
        if (col >= n) {
            col -= n, id = 2, n = outputs.z;
            if (col >= n)
                col -= n, id = 3, n = outputs.w;
        }
    }
    const Matrix &m = mats.m[id];
    // Each thread unpacks one 16-element group: 64 channels x 4 groups.
    const int ch = threadIdx.x / 4, group = threadIdx.x % 4, steps = k / 64;
    const uint2 *w = m.w + size_t(col + ch) * (k / 16) + group;
    const uint8_t *sc = m.sc + size_t(col + ch) * (k / 16) + group;
    auto fetch = [&](int i) {
        bar_expect(&ready[i % 2], sizeof(stage->a));
        tile_load(stage[i % 2].a, &input, i * 128, first, &ready[i % 2]);
    };
    if (!threadIdx.x) {
        bar_init(&ready[0], 1);
        bar_init(&ready[1], 1);
        proxy_fence();
        fetch(0);
    }
    uint2 v = *w;
    float scale = scale_e4m3(*sc);
    auto unpack = [&](int i) {
        unsigned p[8];
        unpack_fp4(v.x, p[0], p[1]);
        unpack_fp4(v.x >> 16, p[2], p[3]);
        unpack_fp4(v.y, p[4], p[5]);
        unpack_fp4(v.y >> 16, p[6], p[7]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            p[j] = scale_pair(p[j], scale);
        }
        stage[i % 2].b[ch][(group * 2) ^ (ch % 8)] = make_uint4(p[0], p[1], p[2], p[3]);
        stage[i % 2].b[ch][(group * 2 + 1) ^ (ch % 8)] = make_uint4(p[4], p[5], p[6], p[7]);
    };
    unpack(0);
    const int token = warp / 4 * 64, channel = warp % 4 * 16;
    float acc[4][2][4] = {};
#pragma unroll 1
    for (int i = 0; i < steps; i++) {
        if (i + 1 < steps) {
            v = w[(i + 1) * 4];
            scale = scale_e4m3(sc[(i + 1) * 4]);
        }
        __syncthreads();
        if (i + 1 < steps) {
            if (!threadIdx.x)
                fetch(i + 1);
            unpack(i + 1);
        }
        bar_wait(&ready[i % 2], i / 2 & 1);
        const BfStage &s = stage[i % 2];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint32_t b[2][2];
#pragma unroll
            for (int c = 0; c < 2; c++)
                load2(b[c], &s.b[channel + c * 8 + lane % 8][(2 * j + lane / 8 % 2) ^ (lane % 8)]);
#pragma unroll
            for (int r = 0; r < 4; r++) {
                uint32_t a[4];
                load4(a, &s.a[token + 16 * r + lane % 16][(2 * j + lane / 16) ^ (lane % 8)]);
#pragma unroll
                for (int c = 0; c < 2; c++)
                    mma_bf16(acc[r][c], a, b[c][0], b[c][1]);
            }
        }
        proxy_fence();
    }
    const float g = *m.g;
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int row = first + token + r * 16 + lane / 4 + j / 2 * 8;
                if (row < rows)
                    m.y[size_t(row) * n + col + channel + c * 8 + lane % 4 * 2 + j % 2] =
                        bf(acc[r][c][j] * g);
            }
}
