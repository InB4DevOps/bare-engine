// BARE LoRA side-branch kernels for NVIDIA GB10 (sm_121a).
//
//   y[m, row_offset + n] (+)= scale * (B (A x_m) + bias)[n]
//
// Every entry point reads its geometry and weights from a device-resident descriptor
// (`GpuLoraLinearSlot`, one per hook in the engine's `d_active_lora` table), so a CUDA
// graph captures a fixed pointer and switching adapters is a host->device copy of the
// table: no recapture. `rank <= 0` exits early (bit-identical to not launching).
//
// Decode / verify (M <= 8) runs two row-independent GEMVs (fixed per-row summation order,
// so row 0 at M = 1 is bit-identical to row 0 at M = 8):
//   lora_shrink_gemv_f32: tmp[m, j] = sum_k x[m, k] A[j, k]                (fp32)
//   lora_expand_*:        y[m, off + n] (+)= scale (sum_j tmp[m, j] B[n, j] + bias[n])
// Prefill (M > 8) runs both products on BF16 tensor cores (mma.m16n8k16, fp32 accumulate)
// through a BF16 [M, r_pad] intermediate.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

struct GpuLoraLinearSlot {
    const bf16* a;     // [r_pad, in_features] row-major (null when inactive)
    const bf16* b;     // [out_rows, r_pad] row-major (null when inactive)
    const bf16* bias;  // [out_rows] or null
    int rank;          // 0 = inactive; r_pad = (rank + 15) & ~15
    int in_features;
    int row_offset;
    int out_rows;
    int ld_out;
    float scale;
};
static_assert(sizeof(GpuLoraLinearSlot) == 48, "GpuLoraLinearSlot layout");

#define LORA_MAX_RANK 128  // row stride of the tmp scratch (f32 and bf16)
#define LORA_MAX_M 8

// output modes
#define LORA_OUT_BF16_ADD 0
#define LORA_OUT_F32_ADD 1
#define LORA_OUT_BF16_WRITE 2

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ int rpad(int r) { return (r + 15) & ~15; }

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __bfloat1622float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ void store_out(void* y, int mode, long long idx, float v, float scale) {
    if (mode == LORA_OUT_F32_ADD) {
        float* yf = reinterpret_cast<float*>(y);
        yf[idx] = yf[idx] + scale * v;
    } else if (mode == LORA_OUT_BF16_ADD) {
        bf16* yb = reinterpret_cast<bf16*>(y);
        yb[idx] = f2bf(bf(yb[idx]) + scale * v);
    } else {
        reinterpret_cast<bf16*>(y)[idx] = f2bf(scale * v);
    }
}

// =======================================================================================
// Decode / verify (M <= 8)
// =======================================================================================

struct LoraEntry {
    const GpuLoraLinearSlot* slot;
    void* y;
    int mode, rank_end, out_end, pad;
};
struct LoraGroup { LoraEntry entries[8]; };
static_assert(sizeof(LoraGroup) == 256);

template<bool Shrink>
__device__ __forceinline__ int lora_index(const LoraGroup& group, int& tile) {
    int g = 0, start = 0;
    for (;;) {
        const auto& entry = group.entries[g];
        const int end = Shrink ? entry.rank_end : entry.out_end;
        if (tile < end) break;
        start = end;
        ++g;
    }
    tile -= start;
    return g;
}

// Two adjacent rank rows per warp. Padded A makes the second read safe for odd ranks.
extern "C" __global__ void __launch_bounds__(64) lora_grouped_shrink_gemv(
    const __grid_constant__ LoraGroup group, const bf16* x, long long ldx, float* tmp, int M) {
    int tile = blockIdx.x;
    const int g = lora_index<true>(group, tile);
    const auto* slot = group.entries[g].slot;
    const int j = tile * 4 + (threadIdx.x >> 5) * 2, lane = threadIdx.x & 31;
    if (j >= slot->rank) return;
    tmp += g * LORA_MAX_M * LORA_MAX_RANK;
    const int K = slot->in_features;
    const bf16* a = slot->a + (long long)j * K;
    float acc[2][8] = {};
    const bool vec = !(K & 7) && !(ldx & 7) && !(reinterpret_cast<uintptr_t>(x) & 15);
    if (vec) {
        for (int k = lane * 8; k < K; k += 256) {
            float w[2][8];
#pragma unroll
            for (int c = 0; c < 2; ++c)
                unpack8(__ldg(reinterpret_cast<const uint4*>(a + c * K + k)), w[c]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= M) continue;
                float xv[8];
                unpack8(*reinterpret_cast<const uint4*>(x + r * ldx + k), xv);
#pragma unroll
                for (int c = 0; c < 2; ++c)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[c][r] = fmaf(w[c][i], xv[i], acc[c][r]);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32)
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    if (r < M) acc[c][r] = fmaf(bf(a[c * K + k]), bf(x[r * ldx + k]), acc[c][r]);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v = warp_sum(acc[c][r]);
            if (!lane && r < M && j + c < slot->rank) tmp[r * LORA_MAX_RANK + j + c] = v;
        }
}

// tmp[m * LORA_MAX_RANK + j] = x_m . A_j (fp32). grid (ceil(r_max / 8)), block 256: warp w
// owns rank row j = 8 blockIdx.x + w for all M rows (lane-strided 8-wide chunks, then a fixed
// xor-tree reduction).
extern "C" __global__ void __launch_bounds__(256) lora_shrink_gemv_f32(const GpuLoraLinearSlot* __restrict__ slot,
                                                                       const bf16* __restrict__ x, long long ldx,
                                                                       float* __restrict__ tmp, int M) {
    const int rank = slot->rank;
    if (rank <= 0) return;
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (j >= rank || M <= 0) return;
    const int K = slot->in_features;
    const bf16* arow = slot->a + (long long)j * K;
    const int nr = M < LORA_MAX_M ? M : LORA_MAX_M;
    float acc[LORA_MAX_M];
#pragma unroll
    for (int r = 0; r < LORA_MAX_M; ++r) acc[r] = 0.0f;
    const bool vec = (K & 7) == 0 && (ldx & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    int k_tail = 0;
    if (vec) {
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            float w[8];
            unpack8(__ldg(reinterpret_cast<const uint4*>(arow + k0)), w);
#pragma unroll
            for (int r = 0; r < LORA_MAX_M; ++r) {
                if (r < nr) {
                    float xv[8];
                    unpack8(*reinterpret_cast<const uint4*>(x + r * ldx + k0), xv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[r] = fmaf(w[i], xv[i], acc[r]);
                }
            }
        }
        k_tail = K;
    }
    for (int k = k_tail + lane; k < K; k += 32) {
        const float w = bf(arow[k]);
#pragma unroll
        for (int r = 0; r < LORA_MAX_M; ++r)
            if (r < nr) acc[r] = fmaf(w, bf(x[r * ldx + k]), acc[r]);
    }
#pragma unroll
    for (int r = 0; r < LORA_MAX_M; ++r) acc[r] = warp_sum(acc[r]);
    if (lane == 0)
        for (int r = 0; r < nr; ++r) tmp[r * LORA_MAX_RANK + j] = acc[r];
}

// y[m * ld_out + row_offset + n] (+)= scale * (tmp_m . B_n + bias[n]) for n < out_rows.
// grid (ceil(n_max / 256)), block 256, thread per output column. `mode` = LORA_OUT_*.
// BF16_WRITE writes 0 when the slot is inactive (rank 0) so a pre-activation delta scratch
// never carries a stale value; the add modes exit early.
__device__ __forceinline__ void expand_gemv_tile(
    const GpuLoraLinearSlot* slot, const float* tmp, void* y, int M, int mode, int tile) {
    __shared__ float ts[LORA_MAX_M][LORA_MAX_RANK];
    const int rank = slot->rank;
    const int n = tile * 256 + threadIdx.x;
    const int nr = M < LORA_MAX_M ? M : LORA_MAX_M;
    if (rank <= 0) {
        if (mode == LORA_OUT_BF16_WRITE && n < slot->out_rows) {
            bf16* yb = reinterpret_cast<bf16*>(y);
            for (int r = 0; r < nr; ++r) yb[(long long)r * slot->ld_out + slot->row_offset + n] = f2bf(0.0f);
        }
        return;
    }
    const int rp = rpad(rank);
    for (int i = threadIdx.x; i < nr * rp; i += 256) {
        const int r = i / rp, j = i % rp;
        ts[r][j] = j < rank ? tmp[r * LORA_MAX_RANK + j] : 0.0f;
    }
    __syncthreads();
    if (n >= slot->out_rows) return;
    const bf16* brow = slot->b + (long long)n * rp;
    float acc[LORA_MAX_M];
#pragma unroll
    for (int r = 0; r < LORA_MAX_M; ++r) acc[r] = 0.0f;
    for (int j0 = 0; j0 < rank; j0 += 8) {
        float w[8];
        unpack8(__ldg(reinterpret_cast<const uint4*>(brow + j0)), w);
#pragma unroll
        for (int r = 0; r < LORA_MAX_M; ++r) {
            if (r < nr) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = fmaf(ts[r][j0 + i], w[i], acc[r]);
            }
        }
    }
    const float bias = slot->bias ? bf(slot->bias[n]) : 0.0f;
    const float scale = slot->scale;
    for (int r = 0; r < nr; ++r)
        store_out(y, mode, (long long)r * slot->ld_out + slot->row_offset + n, acc[r] + bias, scale);
}

extern "C" __global__ void __launch_bounds__(256) lora_expand_gemv(const GpuLoraLinearSlot* __restrict__ slot,
                                                                   const float* __restrict__ tmp,
                                                                   void* __restrict__ y, int M, int mode) {
    expand_gemv_tile(slot, tmp, y, M, mode, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256) lora_grouped_expand_gemv(
    const __grid_constant__ LoraGroup group, const float* tmp, int M) {
    int tile = blockIdx.x;
    const int g = lora_index<false>(group, tile);
    const auto& d = group.entries[g];
    expand_gemv_tile(d.slot, tmp + g * LORA_MAX_M * LORA_MAX_RANK, d.y, M, d.mode, tile);
}

// =======================================================================================
// Prefill (M > 8): C[M, N] = X[M, K] W[N, K]^T on BF16 tensor cores, 64 x 64 tiles, K step
// 32, 4 warps (each 32 x 32 = 2 m16 x 4 n8 MMA tiles), bounds-checked loads (any M, N, K).
// =======================================================================================
#define LT_BM 64
#define LT_BN 64
#define LT_BK 32
#define LT_S 40  // bf16 smem row stride (conflict-free 32-bit fragment reads)

__device__ __forceinline__ void mma_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Loads a [64, 32] tile of a row-major [rows, K] matrix (row stride ld) into smem.
__device__ __forceinline__ void load_tile(bf16 (*dst)[LT_S], const bf16* __restrict__ src, long long ld, int row0,
                                          int rows, int k0, int K, bool vec) {
    for (int i = threadIdx.x; i < LT_BM * (LT_BK / 8); i += 128) {
        const int r = i >> 2, c = (i & 3) * 8;
        const int gr = row0 + r, gk = k0 + c;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < rows) {
            const bf16* p = src + gr * ld + gk;
            if (vec && gk + 8 <= K) {
                v = *reinterpret_cast<const uint4*>(p);
            } else {
                bf16 t[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) t[e] = gk + e < K ? p[e] : f2bf(0.0f);
                v = *reinterpret_cast<const uint4*>(t);
            }
        }
        *reinterpret_cast<uint4*>(&dst[r][c]) = v;
    }
}

// Shared GEMM core; epilogue(row, col, value) applied to every in-range element.
template <typename Epi>
__device__ __forceinline__ void lora_gemm_tile(const bf16* __restrict__ X, long long ldx, const bf16* __restrict__ W,
                                               long long ldw, int M, int N, int K, int tile, Epi epi) {
    __shared__ __align__(16) bf16 As[LT_BM][LT_S];
    __shared__ __align__(16) bf16 Bs[LT_BN][LT_S];
    const int m0 = blockIdx.y * LT_BM, n0 = tile * LT_BN;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, gid = lane >> 2, tq = lane & 3;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    const bool vx = (K & 7) == 0 && (ldx & 7) == 0 && (reinterpret_cast<uintptr_t>(X) & 15) == 0;
    const bool vw = (K & 7) == 0 && (ldw & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0;
    float c[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int q = 0; q < 4; ++q) c[a][b][q] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += LT_BK) {
        __syncthreads();
        load_tile(As, X, ldx, m0, M, k0, K, vx);
        load_tile(Bs, W, ldw, n0, N, k0, K, vw);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < LT_BK; ks += 16) {
            uint32_t af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = wm + mi * 16 + gid;
                af[mi][0] = *reinterpret_cast<const uint32_t*>(&As[r][ks + 2 * tq]);
                af[mi][1] = *reinterpret_cast<const uint32_t*>(&As[r + 8][ks + 2 * tq]);
                af[mi][2] = *reinterpret_cast<const uint32_t*>(&As[r][ks + 2 * tq + 8]);
                af[mi][3] = *reinterpret_cast<const uint32_t*>(&As[r + 8][ks + 2 * tq + 8]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nn = wn + ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[nn][ks + 2 * tq]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[nn][ks + 2 * tq + 8]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) mma_16816(c[mi][ni], af[mi], b0, b1);
            }
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = m0 + wm + mi * 16 + gid + 8 * (q >> 1);
                const int cc = n0 + wn + ni * 8 + 2 * tq + (q & 1);
                if (r < M && cc < N) epi(r, cc, c[mi][ni][q]);
            }
}

// Pass 1: tmp_bf16[m * LORA_MAX_RANK + j] = bf16(x_m . A_j) for j < r_pad (rows rank..r_pad
// of A are zero). grid (ceil(r_max / 64), ceil(M / 64)), block 128.
__device__ __forceinline__ void prefill_shrink_mma_tile(
    const GpuLoraLinearSlot* slot, const bf16* x, long long ldx, bf16* tmp, int M, int tile) {
    const int rank = slot->rank;
    if (rank <= 0) return;
    const int rp = rpad(rank);
    if ((int)tile * LT_BN >= rp) return;
    lora_gemm_tile(x, ldx, slot->a, slot->in_features, M, rp, slot->in_features, tile,
                   [&](int r, int j, float v) { tmp[(long long)r * LORA_MAX_RANK + j] = f2bf(v); });
}

extern "C" __global__ void __launch_bounds__(128) lora_prefill_shrink_mma(const GpuLoraLinearSlot* __restrict__ slot,
                                                                          const bf16* __restrict__ x, long long ldx,
                                                                          bf16* __restrict__ tmp, int M) {
    prefill_shrink_mma_tile(slot, x, ldx, tmp, M, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128) lora_grouped_prefill_shrink_mma(
    const __grid_constant__ LoraGroup group, const bf16* x, long long ldx, bf16* tmp, int M) {
    int tile = blockIdx.x;
    const int g = lora_index<true>(group, tile);
    const auto& d = group.entries[g];
    prefill_shrink_mma_tile(d.slot, x, ldx, tmp + g * M * LORA_MAX_RANK, M, tile);
}

// Pass 2: y[m, off + n] (+)= scale * (tmp_m . B_n + bias[n]). grid (ceil(n_max / 64),
// ceil(M / 64)), block 128. BF16_WRITE writes zeros when inactive.
__device__ __forceinline__ void prefill_expand_mma_tile(
    const GpuLoraLinearSlot* slot, const bf16* tmp, void* y, int M, int mode, int tile) {
    const int rank = slot->rank;
    const int N = slot->out_rows, ld = slot->ld_out, off = slot->row_offset;
    if (rank <= 0) {
        if (mode != LORA_OUT_BF16_WRITE) return;
        bf16* yb = reinterpret_cast<bf16*>(y);
        for (int i = threadIdx.x; i < LT_BM * LT_BN; i += 128) {
            const int r = blockIdx.y * LT_BM + i / LT_BN, n = tile * LT_BN + i % LT_BN;
            if (r < M && n < N) yb[(long long)r * ld + off + n] = f2bf(0.0f);
        }
        return;
    }
    if ((int)tile * LT_BN >= N) return;
    const int rp = rpad(rank);
    const bf16* bias = slot->bias;
    const float scale = slot->scale;
    lora_gemm_tile(tmp, LORA_MAX_RANK, slot->b, rp, M, N, rp, tile, [&](int r, int n, float v) {
        store_out(y, mode, (long long)r * ld + off + n, v + (bias ? bf(bias[n]) : 0.0f), scale);
    });
}

extern "C" __global__ void __launch_bounds__(128) lora_prefill_expand_mma(const GpuLoraLinearSlot* __restrict__ slot,
                                                                          const bf16* __restrict__ tmp,
                                                                          void* __restrict__ y, int M, int mode) {
    prefill_expand_mma_tile(slot, tmp, y, M, mode, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128) lora_grouped_prefill_expand_mma(
    const __grid_constant__ LoraGroup group, const bf16* tmp, int M) {
    int tile = blockIdx.x;
    const int g = lora_index<false>(group, tile);
    const auto& d = group.entries[g];
    prefill_expand_mma_tile(d.slot, tmp + g * M * LORA_MAX_RANK, d.y, M, d.mode, tile);
}

// =======================================================================================
// Static merge: W[off + n, k] += scale * sum_j B[n, j] A[j, k] (fp32), for BF16 weights and
// rowwise-E4M3 weights (dequantize, add, requantize with scale = amax / 448, zero rows 1.0).
// =======================================================================================

// grid (ceil(K / 256), out_rows), block 256.
extern "C" __global__ void __launch_bounds__(256) lora_merge_bf16(bf16* __restrict__ w, long long ldw,
                                                                  const bf16* __restrict__ a, const bf16* __restrict__ b,
                                                                  int rank, int r_pad, int K, int row_offset,
                                                                  float scale) {
    __shared__ float bs[LORA_MAX_RANK];
    // rows on grid.x (vocab-sized heads exceed the 65535 grid.y limit)
    const int n = blockIdx.x;
    for (int j = threadIdx.x; j < rank; j += 256) bs[j] = bf(b[(long long)n * r_pad + j]);
    __syncthreads();
    const int k = blockIdx.y * 256 + threadIdx.x;
    if (k >= K) return;
    float d = 0.0f;
    for (int j = 0; j < rank; ++j) d = fmaf(bs[j], bf(a[(long long)j * K + k]), d);
    bf16* p = w + (long long)(row_offset + n) * ldw + k;
    *p = f2bf(bf(*p) + scale * d);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t v) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(v), __NV_E4M3);
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

// One block per output row; K <= 65536 floats staged in dynamic smem would be too large, so
// the merged row is computed twice (amax pass, then quantize pass). grid out_rows, block 256.
extern "C" __global__ void __launch_bounds__(256) lora_merge_fp8_rowwise(uint8_t* __restrict__ w, long long ldw,
                                                                         float* __restrict__ wscale,
                                                                         const bf16* __restrict__ a,
                                                                         const bf16* __restrict__ b, int rank,
                                                                         int r_pad, int K, int row_offset,
                                                                         float scale) {
    __shared__ float bs[LORA_MAX_RANK];
    __shared__ float red[8];
    const int n = blockIdx.x, row = row_offset + n;
    for (int j = threadIdx.x; j < rank; j += 256) bs[j] = bf(b[(long long)n * r_pad + j]);
    __syncthreads();
    uint8_t* wr = w + (long long)row * ldw;
    const float s_old = wscale[row];
    auto merged = [&](int k) {
        float d = 0.0f;
        for (int j = 0; j < rank; ++j) d = fmaf(bs[j], bf(a[(long long)j * K + k]), d);
        return e4m3_to_f32(wr[k]) * s_old + scale * d;
    };
    float amax = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) amax = fmaxf(amax, fabsf(merged(k)));
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = 0.0f;
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float inv = amax > 0.0f ? 448.0f / amax : 0.0f;
    // every thread must finish reading the old row before anyone overwrites it
    float vals[64];
    int cnt = 0;
    for (int k = threadIdx.x; k < K && cnt < 64; k += 256) vals[cnt++] = merged(k);
    __syncthreads();
    cnt = 0;
    for (int k = threadIdx.x; k < K && cnt < 64; k += 256) {
        const float q = fminf(fmaxf(vals[cnt++] * inv, -448.0f), 448.0f);
        wr[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
    }
    if (threadIdx.x == 0) wscale[row] = amax > 0.0f ? amax / 448.0f : 1.0f;
}

// =======================================================================================
// Per-row adapter indirection (multi-lane batches, M <= 8)
// =======================================================================================
// Row m resolves its descriptor as all_slots[row_adapters[m] * hook_stride + hook_id]
// (row 0 of the table = base, rank 0). Each row runs exactly the per-row arithmetic of the
// single-slot kernels above, so a row is bit-identical to the same adapter launched alone.

__device__ __forceinline__ const GpuLoraLinearSlot* lora_row_slot(const GpuLoraLinearSlot* __restrict__ all,
                                                                   const uint32_t* __restrict__ rows, int stride,
                                                                   int hook, int r) {
    return all + (long long)rows[r] * stride + hook;
}

// One row of lora_shrink_gemv_f32 (same lane order and xor tree).
__device__ __forceinline__ float lora_row_dot(const bf16* __restrict__ arow, const bf16* __restrict__ xrow, int K,
                                              bool vec, int lane) {
    float acc = 0.0f;
    int k_tail = 0;
    if (vec) {
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            float w[8], xv[8];
            unpack8(__ldg(reinterpret_cast<const uint4*>(arow + k0)), w);
            unpack8(*reinterpret_cast<const uint4*>(xrow + k0), xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(w[i], xv[i], acc);
        }
        k_tail = K;
    }
    for (int k = k_tail + lane; k < K; k += 32) acc = fmaf(bf(arow[k]), bf(xrow[k]), acc);
    return warp_sum(acc);
}

// grid (ceil(r_max / 8), M), block 256: warp w of block (x, m) owns rank row 8 x + w of row m.
extern "C" __global__ void __launch_bounds__(256) lora_shrink_gemv_rows_f32(
    const GpuLoraLinearSlot* __restrict__ all, const uint32_t* __restrict__ rows, int stride, int hook,
    const bf16* __restrict__ x, long long ldx, float* __restrict__ tmp, int M) {
    const int r = blockIdx.y;
    if (r >= M || r >= LORA_MAX_M) return;
    const GpuLoraLinearSlot* s = lora_row_slot(all, rows, stride, hook, r);
    const int rank = s->rank;
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (rank <= 0 || j >= rank) return;
    const int K = s->in_features;
    const bool vec = (K & 7) == 0 && (ldx & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    const float acc = lora_row_dot(s->a + (long long)j * K, x + r * ldx, K, vec, lane);
    if (lane == 0) tmp[r * LORA_MAX_RANK + j] = acc;
}

// grid (ceil(n_max / 256), M), block 256: one row per block.y, thread per output column.
extern "C" __global__ void __launch_bounds__(256) lora_expand_gemv_rows(
    const GpuLoraLinearSlot* __restrict__ all, const uint32_t* __restrict__ rows, int stride, int hook,
    const float* __restrict__ tmp, void* __restrict__ y, int M, int mode) {
    __shared__ float ts[LORA_MAX_RANK];
    const int r = blockIdx.y;
    if (r >= M || r >= LORA_MAX_M) return;
    const GpuLoraLinearSlot* s = lora_row_slot(all, rows, stride, hook, r);
    const int rank = s->rank;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (rank <= 0) {
        if (mode == LORA_OUT_BF16_WRITE && n < s->out_rows)
            reinterpret_cast<bf16*>(y)[(long long)r * s->ld_out + s->row_offset + n] = f2bf(0.0f);
        return;
    }
    const int rp = rpad(rank);
    for (int j = threadIdx.x; j < rp; j += 256) ts[j] = j < rank ? tmp[r * LORA_MAX_RANK + j] : 0.0f;
    __syncthreads();
    if (n >= s->out_rows) return;
    const bf16* brow = s->b + (long long)n * rp;
    float acc = 0.0f;
    for (int j0 = 0; j0 < rank; j0 += 8) {
        float w[8];
        unpack8(__ldg(reinterpret_cast<const uint4*>(brow + j0)), w);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(ts[j0 + i], w[i], acc);
    }
    const float bias = s->bias ? bf(s->bias[n]) : 0.0f;
    store_out(y, mode, (long long)r * s->ld_out + s->row_offset + n, acc + bias, s->scale);
}

// =======================================================================================
// Routed MoE expert LoRA (grouped by (token, k) slot, reusing the router's topk_ids)
// =======================================================================================
//   shrink: tmp[p, j]  = x_row(p) . A_{e(p)}[j]                       (fp32)
//   expand: pair modes  y[p * ld + off + n] (+)= scale sum_j tmp[p, j] B_{e(p)}[n, j]
//           topk-sum    y[t * ld + off + n]  = bf16(y + scale sum_{k = 0..topk-1} (...))
// p = t * topk + k is the flat (token, k) slot and e(p) = topk_ids[p]. The input row is the
// token (`x_per_pair == 0`, gate / up) or the slot itself (`x_per_pair == 1`, down over the
// per-slot activations). A / B carry one expert slice per expert, or a single broadcast
// slice when the expert stride is 0. Every slot is computed alone in a fixed order, so the
// result of a slot does not depend on M or on the other slots of the launch.

struct GpuLoraMoeSlot {
    const bf16* a;               // [E_a, r_pad, in_features]
    const bf16* b;               // [E_b, out_rows, r_pad]
    long long a_expert_stride;   // elements (0 = shared slice)
    long long b_expert_stride;   // elements (0 = shared slice)
    int rank;                    // 0 = inactive
    int in_features;
    int row_offset;
    int out_rows;
    int ld_out;
    int topk;
    float scale;
    int pad;
};
static_assert(sizeof(GpuLoraMoeSlot) == 64, "GpuLoraMoeSlot layout");

#define LORA_MOE_PAIR_ADD 0
#define LORA_MOE_PAIR_WRITE 2
#define LORA_MOE_TOPK_SUM_ADD 3

__device__ __forceinline__ const GpuLoraMoeSlot* lora_moe_slot(const GpuLoraMoeSlot* __restrict__ single,
                                                               const GpuLoraMoeSlot* __restrict__ all,
                                                               const uint32_t* __restrict__ rows, int stride,
                                                               int hook, int tok) {
    return rows ? all + (long long)rows[tok] * stride + hook : single;
}

// grid (ceil(r_max / 8), n_pairs), block 256: warp w of block (x, p) owns rank row 8 x + w.
extern "C" __global__ void __launch_bounds__(256) lora_moe_shrink_f32(
    const GpuLoraMoeSlot* __restrict__ single, const GpuLoraMoeSlot* __restrict__ all,
    const uint32_t* __restrict__ rows, int stride, int hook, const bf16* __restrict__ x, long long ldx,
    int x_per_pair, const int* __restrict__ topk_ids, int topk, float* __restrict__ tmp) {
    const int p = blockIdx.y, tok = p / topk;
    const GpuLoraMoeSlot* s = lora_moe_slot(single, all, rows, stride, hook, tok);
    const int rank = s->rank;
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (rank <= 0 || j >= rank) return;
    const int e = topk_ids[p];
    if (e < 0) {
        if (lane == 0) tmp[(long long)p * LORA_MAX_RANK + j] = 0.0f;
        return;
    }
    const int K = s->in_features;
    const bf16* arow = s->a + (long long)e * s->a_expert_stride + (long long)j * K;
    const bf16* xrow = x + (long long)(x_per_pair ? p : tok) * ldx;
    const bool vec = (K & 7) == 0 && (ldx & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    const float acc = lora_row_dot(arow, xrow, K, vec, lane);
    if (lane == 0) tmp[(long long)p * LORA_MAX_RANK + j] = acc;
}

__device__ __forceinline__ float lora_moe_dot_b(const GpuLoraMoeSlot* s, int e, int n, const float* ts, int rank) {
    const int rp = rpad(rank);
    const bf16* brow = s->b + (long long)e * s->b_expert_stride + (long long)n * rp;
    float acc = 0.0f;
    for (int j0 = 0; j0 < rank; j0 += 8) {
        float w[8];
        unpack8(__ldg(reinterpret_cast<const uint4*>(brow + j0)), w);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(ts[j0 + i], w[i], acc);
    }
    return acc;
}

// grid (ceil(n_max / 256), n_rows), block 256. Pair modes: n_rows = pairs; topk-sum mode:
// n_rows = tokens (topk <= 8), the slots of a token summed in ascending k.
extern "C" __global__ void __launch_bounds__(256) lora_moe_expand(
    const GpuLoraMoeSlot* __restrict__ single, const GpuLoraMoeSlot* __restrict__ all,
    const uint32_t* __restrict__ rows, int stride, int hook, const int* __restrict__ topk_ids, int topk,
    const float* __restrict__ tmp, bf16* __restrict__ y, int mode) {
    __shared__ float ts[LORA_MAX_M][LORA_MAX_RANK];
    const int row = blockIdx.y;
    const int tok = mode == LORA_MOE_TOPK_SUM_ADD ? row : row / topk;
    const GpuLoraMoeSlot* s = lora_moe_slot(single, all, rows, stride, hook, tok);
    const int rank = s->rank;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (rank <= 0) {
        if (mode == LORA_MOE_PAIR_WRITE && n < s->out_rows)
            y[(long long)row * s->ld_out + s->row_offset + n] = f2bf(0.0f);
        return;
    }
    const int rp = rpad(rank);
    const int nk = mode == LORA_MOE_TOPK_SUM_ADD ? topk : 1;
    const int p0 = mode == LORA_MOE_TOPK_SUM_ADD ? row * topk : row;
    for (int i = threadIdx.x; i < nk * rp; i += 256) {
        const int k = i / rp, j = i % rp;
        ts[k][j] = j < rank ? tmp[(long long)(p0 + k) * LORA_MAX_RANK + j] : 0.0f;
    }
    __syncthreads();
    if (n >= s->out_rows) return;
    const long long idx = (long long)row * s->ld_out + s->row_offset + n;
    if (mode == LORA_MOE_TOPK_SUM_ADD) {
        float total = 0.0f;
        for (int k = 0; k < nk; ++k) {
            const int e = topk_ids[p0 + k];
            if (e >= 0) total += lora_moe_dot_b(s, e, n, ts[k], rank);
        }
        y[idx] = f2bf(bf(y[idx]) + s->scale * total);
        return;
    }
    const int e = topk_ids[p0];
    const float acc = e >= 0 ? lora_moe_dot_b(s, e, n, ts[0], rank) : 0.0f;
    if (mode == LORA_MOE_PAIR_WRITE) y[idx] = f2bf(s->scale * acc);
    else y[idx] = f2bf(bf(y[idx]) + s->scale * acc);
}
