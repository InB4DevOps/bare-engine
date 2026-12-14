// Long-prefill 128-token x 128-projection collective. One warp feeds two
// shared stages; eight compute warps consume four neighboring channel tiles.
// The upload layout already makes a full stripe of weights/scales contiguous.
#include <cuda.h>

namespace nvfp4_tma {
struct Maps {
    CUtensorMap a, as, w, ws, up, us;
};
constexpr int smem_bytes = 2 * (16384 + 16384 + 2048 + 2048);
struct Stage {
    uint4 a[128][8];
    uint4 b[128][8];
    uint4 sb[128];
    uint4 sa[128];
};
static_assert(sizeof(Stage) * 2 == smem_bytes);

__device__ __forceinline__ uint32_t shared(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void wait(uint32_t bar, int parity) {
    asm volatile("{ .reg .pred p; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; "
                 "@!p bra wait_loop; }" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tile_load(void *dst, const CUtensorMap *map, int x, int y, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3}],[%4];"
                 :: "r"(shared(dst)), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

template<bool Fused, bool Quantize = false>
__device__ __forceinline__ void project(
    const Maps *maps, const float *ig, const float *wg, const float *ug, __nv_bfloat16 *out,
    int rows, const float *down_global = nullptr) {
    constexpr int k = Fused ? 5120 : 17408, n = Fused ? 17408 : 5120;
    constexpr int channels = Fused ? 64 : 128;
    const int first = blockIdx.x * 128, col = blockIdx.y * channels;
    extern __shared__ __align__(1024) unsigned char storage[];
    auto *stage = reinterpret_cast<Stage *>(storage);
    __shared__ uint64_t ready[2], empty[2];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(shared(&ready[i])) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 8;" :: "r"(shared(&empty[i])) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane != 0) return;
        const int base_s = (col / 512 * 512) * (k / 256) + col % 512;
        for (int stripe = 0; stripe < k / 256; ++stripe) {
            const int s = stripe % 2, phase = stripe / 2 % 2;
            if (stripe >= 2) wait(shared(&empty[s]), phase ^ 1);
            const uint32_t bar = shared(&ready[s]);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                         :: "r"(bar), "r"(int(sizeof(Stage))) : "memory");
            tile_load(stage[s].a, &maps->a, stripe * 128, first, bar);
            tile_load(stage[s].sa, &maps->as, stripe * 16, first, bar);
            tile_load(stage[s].b, &maps->w, 0, base_s + stripe * 512, bar);
            tile_load(stage[s].sb, &maps->ws, 0, base_s + stripe * 512, bar);
            if constexpr (Fused) {
                tile_load(stage[s].b + channels, &maps->up, 0, base_s + stripe * 512, bar);
                tile_load(stage[s].sb + channels, &maps->us, 0, base_s + stripe * 512, bar);
            }
        }
        return;
    }

    const int token = warp / 4 * 64, channel = warp % 4 * (channels / 4);
    float acc[4][4][4] = {};
    for (int stripe = 0; stripe < k / 256; ++stripe) {
        const int s = stripe % 2;
        wait(shared(&ready[s]), stripe / 2 % 2);
        uint4 b[4][2], sb[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int ch = channel + (Fused ? c / 2 + (c % 2) * 8 : c) * 8 + lane / 4;
            const int part = lane % 4 * 2 ^ ch % 8;
            b[c][0] = stage[s].b[ch][part];
            b[c][1] = stage[s].b[ch][part ^ 1];
            sb[c] = stage[s].sb[ch];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int sr = token + r * 16 + lane / 4 + lane % 2 * 8;
            const uint4 sa = stage[s].sa[sr];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int part = (2 * j + lane / 16) ^ (lane % 8);
                uint32_t a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"(shared(&stage[s].a[token + 16 * r + lane % 16][part])) : "memory");
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 v = b[c][j / 2];
                    nq_mma_nvfp4(acc[r][c], a, j % 2 ? v.z : v.x, j % 2 ? v.w : v.y,
                                 stripe_word(sa, j), stripe_word(sb[c], j));
                }
            }
        }
        // The producer overwrites this storage through the asynchronous
        // proxy. Finish every lane's generic-proxy reads before releasing it.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(shared(&empty[s])) : "memory");
    }
    const float alpha = (1.f / *ig) * (1.f / *wg);
    const float up_alpha = Fused ? (1.f / *ig) * (1.f / *ug) : 0.f;
    if constexpr (Quantize) {
        // Scales immediately follow the live packed rows, without tile padding.
        store_quantized_gate_up(acc, alpha, up_alpha, out, down_global, rows,
                                first + token, col + channel);
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < channels / 32; ++c) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row = first + token + r * 16 + lane / 4 + (j / 2) * 8;
                    const int ch = col + channel + c * 8 + lane % 4 * 2 + j % 2;
                    auto v = __float2bfloat16_rn(acc[r][Fused ? 2 * c : c][j] * alpha);
                    if constexpr (Fused)
                        v = swiglu_product(v, __float2bfloat16_rn(acc[r][2 * c + 1][j] * up_alpha));
                    if (row < rows) out[row * n + ch] = v;
                }
            }
        }
    }
}
}

extern "C" __global__ __launch_bounds__(288) void qwen35_nvfp4_gate_up_tma(
    const __grid_constant__ nvfp4_tma::Maps maps, const float *ig, const float *wg,
    const float *ug, __nv_bfloat16 *out, int rows) {
    nvfp4_tma::project<true>(&maps, ig, wg, ug, out, rows);
}
extern "C" __global__ __launch_bounds__(288) void qwen35_nvfp4_down_tma(
    const __grid_constant__ nvfp4_tma::Maps maps, const float *ig, const float *wg,
    const float *ug, __nv_bfloat16 *out, int rows) {
    nvfp4_tma::project<false>(&maps, ig, wg, nullptr, out, rows);
}
extern "C" __global__ __launch_bounds__(288) void qwen35_nvfp4_gate_up_quantized_tma(
    const __grid_constant__ nvfp4_tma::Maps maps, const float *ig, const float *wg,
    const float *ug, __nv_bfloat16 *out, int rows, const float *down_global) {
    nvfp4_tma::project<true, true>(&maps, ig, wg, ug, out, rows, down_global);
}
