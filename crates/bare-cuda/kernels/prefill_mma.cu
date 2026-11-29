// Tensor-core batched-prefill kernels, compiled as their own module (prefill_mma.cubin).
// Keeping them out of inkling2.cu leaves every decode/verify kernel there compiled exactly
// as before (sharing a translation unit changed ptxas register allocation elsewhere).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

// Helpers (same definitions as inkling2.cu).
__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte) {
    __half2 h = __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
    return __half22float2(h);
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float val) {
    __nv_bfloat16 b = __float2bfloat16(val);
    return __nv_bfloat16_raw(b).x;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t s = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    float val;
    if (exp == 0) {
        val = ldexpf((float)mant * 0.125f, -6);
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return s ? -val : val;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t bits) {
    if (bits == 0xFFu) return 0.0f;
    return exp2f((float)((int)bits - 127));
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Tensor-core batched prefill (M > 8 tokens): BF16 mma.sync.m16n8k16 with FP32 accumulation.
//
// These kernels are used only for batched prefill; speculative verify/decode (M <= 8) never runs them, so
// decode numerics and K-invariance are untouched. Their rounding differs from the CUDA-core
// prefill path (FP32 MMA accumulation order), which `--exact-prefill` keeps available.
//
// NVFP4 / MXFP8 weights dequantize exactly into BF16: an e2m1 value (<= 2 significant bits)
// times an e4m3 block scale (<= 4 bits) or a power-of-two ue8m0 scale fits BF16's 8-bit
// significand. The per-expert FP32 global scale is applied to the FP32 accumulators in the
// epilogue, so weight quantization adds no rounding beyond the reference kernels.

#define PM_TM 64             // tokens per CTA tile (= MoE work-item size)
#define PM_BN 128            // output rows per CTA tile
#define PM_BK 32             // K per shared-memory stage
#define PM_LDS (PM_BK + 8)   // padded row stride (bf16): conflict-free 32-bit fragment loads
#define PM_THREADS 256       // 8 warps: 2 (tokens) x 4 (rows), each 32 x 32

#define PM_FMT_BF16 0
#define PM_FMT_NVFP4 1
#define PM_FMT_MXFP8 2

__device__ __forceinline__ void pm_mma_16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 16-byte async global->shared copy; src_bytes = 0 zero-fills the destination.
__device__ __forceinline__ void pm_cp_async16(void* smem, const void* gmem, int src_bytes) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void pm_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void pm_cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// One PM_BK stage. As: [PM_TM][PM_LDS] tokens x K; Bs: [PM_BN][PM_LDS] rows x K.
// Warp (wm, wn) accumulates tokens [wm*32, +32) x rows [wn*32, +32): acc[2 m16][4 n8][4].
__device__ __forceinline__ void pm_mma_stage(
    const uint16_t* __restrict__ As,
    const uint16_t* __restrict__ Bs,
    int wm,
    int wn,
    int lane,
    float acc[2][4][4]
) {
    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int ks = 0; ks < PM_BK; ks += 16) {
        uint32_t a[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint16_t* ar0 = As + (wm * 32 + mi * 16 + gid) * PM_LDS + ks + tq * 2;
            const uint16_t* ar1 = ar0 + 8 * PM_LDS;
            a[mi][0] = *reinterpret_cast<const uint32_t*>(ar0);
            a[mi][1] = *reinterpret_cast<const uint32_t*>(ar1);
            a[mi][2] = *reinterpret_cast<const uint32_t*>(ar0 + 8);
            a[mi][3] = *reinterpret_cast<const uint32_t*>(ar1 + 8);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint16_t* br = Bs + (wn * 32 + ni * 8 + gid) * PM_LDS + ks + tq * 2;
            uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(br), *reinterpret_cast<const uint32_t*>(br + 8)};
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) pm_mma_16816(acc[mi][ni], a[mi], b);
        }
    }
}

// Async A tile: PM_TM rows x PM_BK bf16 = 256 chunks of 16 B, one per thread.
// Null rows zero-fill (the source pointer is then only a valid placeholder).
__device__ __forceinline__ void pm_issue_a(uint16_t* As, const uint16_t* const* rows, const uint16_t* dummy, int k0) {
    int r = threadIdx.x >> 2;
    int c = threadIdx.x & 3;
    const uint16_t* src = rows[r];
    pm_cp_async16(As + r * PM_LDS + c * 8, src ? src + k0 + c * 8 : dummy, src ? 16 : 0);
}

// Async dense BF16 B tile: PM_BN rows x PM_BK = 512 chunks, two per thread.
__device__ __forceinline__ void pm_issue_b_bf16(uint16_t* Bs, const uint16_t* const* rows, const uint16_t* dummy, int k0) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = threadIdx.x + it * PM_THREADS;
        int r = idx >> 2;
        int c = idx & 3;
        const uint16_t* src = rows[r];
        pm_cp_async16(Bs + r * PM_LDS + c * 8, src ? src + k0 + c * 8 : dummy, src ? 16 : 0);
    }
}

// Quantized expert B tile, fetched into registers a stage ahead and dequantized into
// shared memory after the current stage's MMAs. Two threads per row, 16 values each.
// Values are exact in BF16 (e2m1 x e4m3, or e4m3 x 2^k); NVFP4's FP32 global scale is
// applied in the epilogue.
struct PmQuantRegs {
    uint4 w;     // NVFP4: .x,.y = 8 packed bytes; MXFP8: 16 fp8 bytes
    float scale;
};

template <int FMT>
__device__ __forceinline__ void pm_fetch_b_quant(
    PmQuantRegs& q, const uint8_t* __restrict__ weight, const uint8_t* __restrict__ scale,
    size_t row_base, int k_dim, int k0
) {
    int r = threadIdx.x >> 1;
    int half = threadIdx.x & 1;
    size_t grow = row_base + r;
    int kk = k0 + half * 16;
    if constexpr (FMT == PM_FMT_NVFP4) {
        uint2 w = __ldg(reinterpret_cast<const uint2*>(weight + grow * (k_dim >> 1) + (kk >> 1)));
        q.w = make_uint4(w.x, w.y, 0, 0);
        q.scale = fp8_e4m3_to_f32(__ldg(scale + grow * (k_dim >> 4) + (kk >> 4)));
    } else {
        q.w = __ldg(reinterpret_cast<const uint4*>(weight + grow * k_dim + kk));
        q.scale = ue8m0_to_f32(__ldg(scale + grow * (k_dim >> 5) + (kk >> 5)));
    }
}

template <int FMT>
__device__ __forceinline__ void pm_store_b_quant(uint16_t* Bs, const PmQuantRegs& q) {
    int r = threadIdx.x >> 1;
    int half = threadIdx.x & 1;
    uint32_t out[8];
    if constexpr (FMT == PM_FMT_NVFP4) {
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&q.w);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = e2m1x2_to_f32x2(wb[j]);
            __nv_bfloat162 p = __floats2bfloat162_rn(f.x * q.scale, f.y * q.scale);
            out[j] = *reinterpret_cast<uint32_t*>(&p);
        }
    } else {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&q.w);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = fp8x2_to_f32x2(wp[j]);
            __nv_bfloat162 p = __floats2bfloat162_rn(f.x * q.scale, f.y * q.scale);
            out[j] = *reinterpret_cast<uint32_t*>(&p);
        }
    }
    uint4* dst = reinterpret_cast<uint4*>(Bs + r * PM_LDS + half * 16);
    dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
    dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
}

// Double-buffered main loop over K. B is either dense BF16 (async rows) or a quantized
// expert (register-staged). Accumulates the warp's 32 x 32 tile into acc.
template <int FMT>
__device__ __forceinline__ void pm_gemm_mainloop(
    uint16_t (*As)[PM_TM * PM_LDS],
    uint16_t (*Bs)[PM_BN * PM_LDS],
    const uint16_t* const* arow,
    const uint16_t* const* brow,       // PM_FMT_BF16 only
    const uint16_t* dummy,
    const uint8_t* __restrict__ qweight, // quantized formats only
    const uint8_t* __restrict__ qscale,
    size_t qrow_base,
    int k_dim,
    float acc[2][4][4]
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp & 1;
    int wn = warp >> 1;
    int nk = k_dim / PM_BK;
    PmQuantRegs q;

    pm_issue_a(As[0], arow, dummy, 0);
    if constexpr (FMT == PM_FMT_BF16) {
        pm_issue_b_bf16(Bs[0], brow, dummy, 0);
    } else {
        pm_fetch_b_quant<FMT>(q, qweight, qscale, qrow_base, k_dim, 0);
        pm_store_b_quant<FMT>(Bs[0], q);
    }
    pm_cp_async_commit();

    for (int kb = 0; kb < nk; ++kb) {
        int cur = kb & 1;
        bool more = kb + 1 < nk;
        if (more) {
            int k1 = (kb + 1) * PM_BK;
            pm_issue_a(As[cur ^ 1], arow, dummy, k1);
            if constexpr (FMT == PM_FMT_BF16) {
                pm_issue_b_bf16(Bs[cur ^ 1], brow, dummy, k1);
            } else {
                pm_fetch_b_quant<FMT>(q, qweight, qscale, qrow_base, k_dim, k1);
            }
        }
        pm_cp_async_commit();
        pm_cp_async_wait<1>();
        __syncthreads();
        pm_mma_stage(As[cur], Bs[cur], wm, wn, lane, acc);
        if constexpr (FMT != PM_FMT_BF16) {
            // Stage cur^1 was last read before the previous iteration's closing barrier.
            if (more) pm_store_b_quant<FMT>(Bs[cur ^ 1], q);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void pm_zero_acc(float acc[2][4][4]) {
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;
}

// ---------------------------------------------------------------------------------------
// Dense BF16 GEMM: out[t][n] = sum_k x[t][k] * w[n][k]. k % 32 == 0.
// Grid: (ceil(m / 64), ceil(n / 128)), block 256; token tiles fastest so CTAs sharing
// weight rows run together and reuse them through L2.
// ---------------------------------------------------------------------------------------
template <bool OUT_F32, typename OutT>
__device__ __forceinline__ void linear_bf16_mma_prefill_impl(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    OutT* __restrict__ out
) {
    __shared__ __align__(16) uint16_t As[2][PM_TM * PM_LDS];
    __shared__ __align__(16) uint16_t Bs[2][PM_BN * PM_LDS];
    __shared__ const uint16_t* arow[PM_TM];
    __shared__ const uint16_t* brow[PM_BN];

    int t0 = blockIdx.x * PM_TM;
    int n0 = blockIdx.y * PM_BN;
    if (threadIdx.x < PM_TM) {
        int t = t0 + threadIdx.x;
        arow[threadIdx.x] = (t < m_tokens) ? x + (size_t)t * k : nullptr;
    }
    if (threadIdx.x < PM_BN) {
        int row = n0 + threadIdx.x;
        brow[threadIdx.x] = (row < n) ? w + (size_t)row * k : nullptr;
    }
    __syncthreads();

    float acc[2][4][4];
    pm_zero_acc(acc);
    pm_gemm_mainloop<PM_FMT_BF16>(As, Bs, arow, brow, x, nullptr, nullptr, 0, k, acc);

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp & 1;
    int wn = warp >> 1;
    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn * 32 + ni * 8 + tq * 2;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int t = t0 + wm * 32 + mi * 16 + gid + hh * 8;
                if (t >= m_tokens) continue;
                float v0 = acc[mi][ni][2 * hh];
                float v1 = acc[mi][ni][2 * hh + 1];
                size_t o = (size_t)t * n + col;
                if constexpr (OUT_F32) {
                    if (col < n) out[o] = v0;
                    if (col + 1 < n) out[o + 1] = v1;
                } else {
                    if (col < n) out[o] = f32_to_bf16(v0);
                    if (col + 1 < n) out[o + 1] = f32_to_bf16(v1);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(PM_THREADS) linear_bf16_mma_prefill_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    linear_bf16_mma_prefill_impl<false>(x, w, m_tokens, k, n, out);
}

extern "C" __global__ void __launch_bounds__(PM_THREADS) linear_bf16_mma_prefill_f32(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    linear_bf16_mma_prefill_impl<true>(x, w, m_tokens, k, n, out);
}

// ---------------------------------------------------------------------------------------
// MoE grouping for the MMA kernels: slots sorted expert-major (flat order within an
// expert) and split into work items of <= PM_TM slots: work[i] = (expert, start, count, 0).
// One block of 256 threads (n_experts <= 256).
// ---------------------------------------------------------------------------------------
extern "C" __global__ void moe_group_experts_mma(
    const int* __restrict__ topk_ids,
    int m_tokens,
    int n_experts,
    int* __restrict__ sorted_slots,
    int4* __restrict__ work,
    int* __restrict__ num_work
) {
    __shared__ int cnt[256];
    __shared__ int off[256];
    int e = threadIdx.x;
    int total = m_tokens * 8;
    int c = 0;
    if (e < n_experts) {
        for (int flat = 0; flat < total; ++flat) {
            if (topk_ids[flat] == e) ++c;
        }
        cnt[e] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0;
        int wn = 0;
        for (int i = 0; i < n_experts; ++i) {
            off[i] = o;
            for (int s = 0; s < cnt[i]; s += PM_TM) {
                work[wn++] = make_int4(i, o + s, min(PM_TM, cnt[i] - s), 0);
            }
            o += cnt[i];
        }
        *num_work = wn;
    }
    __syncthreads();
    if (e < n_experts && c > 0) {
        int o = off[e];
        for (int flat = 0; flat < total; ++flat) {
            if (topk_ids[flat] == e) sorted_slots[o++] = flat;
        }
    }
}

// ---------------------------------------------------------------------------------------
// Expert W13 + gated activation. Gate/up rows are interleaved (row 2j = gate j, 2j+1 = up j),
// so each thread's C-fragment column pair (2q, 2q+1) is one (gate, up) pair.
// Grid: ((2 * inter) / 128, max_work), block 256.
// ---------------------------------------------------------------------------------------
template <int FMT>
__device__ __forceinline__ void moe_w13_mma_impl(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_outer_denom,
    const int* __restrict__ sorted_slots,
    const int4* __restrict__ work,
    const int* __restrict__ num_work,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out
) {
    if ((int)blockIdx.y >= *num_work) return;
    __shared__ __align__(16) uint16_t As[2][PM_TM * PM_LDS];
    __shared__ __align__(16) uint16_t Bs[2][PM_BN * PM_LDS];
    __shared__ const uint16_t* arow[PM_TM];
    __shared__ int s_slot[PM_TM];

    int4 wi = work[blockIdx.y];
    int e = wi.x;
    if (threadIdx.x < PM_TM) {
        int i = threadIdx.x;
        int sl = (i < wi.z) ? sorted_slots[wi.y + i] : -1;
        s_slot[i] = sl;
        arow[i] = (sl >= 0) ? x + (size_t)(sl >> 3) * hidden : nullptr;
    }
    __syncthreads();

    int rows = 2 * inter;
    int r0 = blockIdx.x * PM_BN;
    float acc[2][4][4];
    pm_zero_acc(acc);
    pm_gemm_mainloop<FMT>(As, Bs, arow, nullptr, x, w13_weight, w13_scale, (size_t)e * rows + r0, hidden, acc);

    float gs = (FMT == PM_FMT_NVFP4) ? w13_amax[e] / w13_outer_denom[0] : 1.0f;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp & 1;
    int wn = warp >> 1;
    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int j = (r0 + wn * 32 + ni * 8 + tq * 2) >> 1;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int sl = s_slot[wm * 32 + mi * 16 + gid + hh * 8];
                if (sl < 0) continue;
                float g = acc[mi][ni][2 * hh] * gs;
                float u = acc[mi][ni][2 * hh + 1] * gs;
                float sig = sigmoidf(g);
                float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
                float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
                act_out[(size_t)sl * inter + j] = f32_to_bf16(g_cap * sig * u_cap * topk_weights[sl]);
            }
        }
    }
}

#define PM_W13_PARAMS \
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w13_weight, \
    const uint8_t* __restrict__ w13_scale, const float* __restrict__ w13_amax, \
    const float* __restrict__ w13_outer_denom, const int* __restrict__ sorted_slots, \
    const int4* __restrict__ work, const int* __restrict__ num_work, \
    const float* __restrict__ topk_weights, int hidden, int inter, float gate_cap, \
    float up_cap, uint16_t* __restrict__ act_out
#define PM_W13_ARGS x, w13_weight, w13_scale, w13_amax, w13_outer_denom, sorted_slots, work, \
    num_work, topk_weights, hidden, inter, gate_cap, up_cap, act_out

extern "C" __global__ void __launch_bounds__(PM_THREADS) moe_nvfp4_w13_mma(PM_W13_PARAMS) {
    moe_w13_mma_impl<PM_FMT_NVFP4>(PM_W13_ARGS);
}

// MXFP8 experts: w13_amax / w13_outer_denom unused (pass null).
extern "C" __global__ void __launch_bounds__(PM_THREADS) moe_mxfp8_w13_mma(PM_W13_PARAMS) {
    moe_w13_mma_impl<PM_FMT_MXFP8>(PM_W13_ARGS);
}

// ---------------------------------------------------------------------------------------
// Expert W2: part[slot][row] = sum_k act[slot][k] * W2_e[row][k] (summed per token later in
// top-k order by moe_w2_reduce_bf16). Grid: (hidden / 128, max_work), block 256.
// ---------------------------------------------------------------------------------------
template <int FMT>
__device__ __forceinline__ void moe_w2_mma_impl(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_outer_denom,
    const int* __restrict__ sorted_slots,
    const int4* __restrict__ work,
    const int* __restrict__ num_work,
    int hidden,
    int inter,
    float* __restrict__ part_f32
) {
    if ((int)blockIdx.y >= *num_work) return;
    __shared__ __align__(16) uint16_t As[2][PM_TM * PM_LDS];
    __shared__ __align__(16) uint16_t Bs[2][PM_BN * PM_LDS];
    __shared__ const uint16_t* arow[PM_TM];
    __shared__ int s_slot[PM_TM];

    int4 wi = work[blockIdx.y];
    int e = wi.x;
    if (threadIdx.x < PM_TM) {
        int i = threadIdx.x;
        int sl = (i < wi.z) ? sorted_slots[wi.y + i] : -1;
        s_slot[i] = sl;
        arow[i] = (sl >= 0) ? act + (size_t)sl * inter : nullptr;
    }
    __syncthreads();

    int r0 = blockIdx.x * PM_BN;
    float acc[2][4][4];
    pm_zero_acc(acc);
    pm_gemm_mainloop<FMT>(As, Bs, arow, nullptr, act, w2_weight, w2_scale, (size_t)e * hidden + r0, inter, acc);

    float gs = (FMT == PM_FMT_NVFP4) ? w2_amax[e] / w2_outer_denom[0] : 1.0f;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp & 1;
    int wn = warp >> 1;
    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = r0 + wn * 32 + ni * 8 + tq * 2;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int sl = s_slot[wm * 32 + mi * 16 + gid + hh * 8];
                if (sl < 0) continue;
                float2 v = make_float2(acc[mi][ni][2 * hh] * gs, acc[mi][ni][2 * hh + 1] * gs);
                *reinterpret_cast<float2*>(part_f32 + (size_t)sl * hidden + col) = v;
            }
        }
    }
}

#define PM_W2_PARAMS \
    const uint16_t* __restrict__ act, const uint8_t* __restrict__ w2_weight, \
    const uint8_t* __restrict__ w2_scale, const float* __restrict__ w2_amax, \
    const float* __restrict__ w2_outer_denom, const int* __restrict__ sorted_slots, \
    const int4* __restrict__ work, const int* __restrict__ num_work, int hidden, int inter, \
    float* __restrict__ part_f32
#define PM_W2_ARGS act, w2_weight, w2_scale, w2_amax, w2_outer_denom, sorted_slots, work, \
    num_work, hidden, inter, part_f32

extern "C" __global__ void __launch_bounds__(PM_THREADS) moe_nvfp4_w2_mma(PM_W2_PARAMS) {
    moe_w2_mma_impl<PM_FMT_NVFP4>(PM_W2_ARGS);
}

// MXFP8 experts: w2_amax / w2_outer_denom unused (pass null).
extern "C" __global__ void __launch_bounds__(PM_THREADS) moe_mxfp8_w2_mma(PM_W2_PARAMS) {
    moe_w2_mma_impl<PM_FMT_MXFP8>(PM_W2_ARGS);
}

// ---------------------------------------------------------------------------------------
// FlashAttention-2-style batched-prefill attention on tensor cores (head_dim 128).
// One CTA per (query head, 64-token tile); 4 warps x 16 query rows. Per 64-key tile:
// S = Q K^T (BF16 MMA, FP32 accumulate), scale + relative-position bias, online softmax,
// O += P V. Each row attends to [kv_start(p), p] with p its absolute position, honoring the
// sliding window; keys live in a ring of kv_cap slots. Writes O / l (FP32) and
// lse = m + ln(l) for the gate/sink step, matching attention_gqa_flash_splitk + reduce.
// Grid: (ceil(m / 64), num_q_heads), block 128.
// ---------------------------------------------------------------------------------------
#define PA_KT 64                 // keys per tile
#define PA_KLD (128 + 8)         // Ks row stride (bf16)
#define PA_VLD (PA_KT + 8)       // Vt row stride (bf16)

extern "C" __global__ void __launch_bounds__(128) attention_prefill_mma_f32(
    const uint16_t* __restrict__ q,         // [m][num_q_heads][128]
    const uint16_t* __restrict__ k_cache,   // [kv_cap][num_kv_heads * 128]
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,  // [m][num_q_heads][rel_extent]
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    float attn_scale,
    float* __restrict__ out_f32,            // [m][num_q_heads][128]
    float* __restrict__ lse_f32             // [m][num_q_heads]
) {
    __shared__ __align__(16) uint16_t Ks[PA_KT * PA_KLD];
    __shared__ __align__(16) uint16_t Vt[128 * PA_VLD];

    int h = blockIdx.y;
    int kv_h = h / (num_q_heads / num_kv_heads);
    int kv_dim = num_kv_heads * 128;
    int t0 = blockIdx.x * 64;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tq = lane & 3;
    int base_pos = *base_pos_ptr;

    // This thread's two query rows (gid, gid + 8 within the warp's 16).
    int tr[2] = {t0 + warp * 16 + gid, t0 + warp * 16 + gid + 8};
    int pos[2], lo[2];
    bool live[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        live[i] = tr[i] < m_tokens;
        pos[i] = base_pos + tr[i];
        lo[i] = (window_size > 0 && pos[i] >= window_size) ? pos[i] - window_size + 1 : 0;
    }

    // Q fragments for 8 k-steps of 16 over head_dim 128.
    uint32_t qa[8][4];
    {
        const uint16_t* q0 = live[0] ? q + ((size_t)tr[0] * num_q_heads + h) * 128 : nullptr;
        const uint16_t* q1 = live[1] ? q + ((size_t)tr[1] * num_q_heads + h) * 128 : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c = ks * 16 + tq * 2;
            qa[ks][0] = q0 ? *reinterpret_cast<const uint32_t*>(q0 + c) : 0u;
            qa[ks][1] = q1 ? *reinterpret_cast<const uint32_t*>(q1 + c) : 0u;
            qa[ks][2] = q0 ? *reinterpret_cast<const uint32_t*>(q0 + c + 8) : 0u;
            qa[ks][3] = q1 ? *reinterpret_cast<const uint32_t*>(q1 + c + 8) : 0u;
        }
    }

    float o[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[dn][i] = 0.0f;
    float mrow[2] = {-1e30f, -1e30f};
    float lrow[2] = {0.0f, 0.0f};

    int tile_last = min(t0 + 63, m_tokens - 1);
    int first_pos = base_pos + t0;
    int kv_lo = (window_size > 0 && first_pos >= window_size) ? first_pos - window_size + 1 : 0;
    int kv_hi = base_pos + tile_last;
    const uint16_t* rb[2] = {
        live[0] ? rel_bias + ((size_t)tr[0] * num_q_heads + h) * rel_extent : nullptr,
        live[1] ? rel_bias + ((size_t)tr[1] * num_q_heads + h) * rel_extent : nullptr,
    };

    for (int kt = kv_lo; kt <= kv_hi; kt += PA_KT) {
        // Stage K (row-major) and V^T for keys kt .. kt + 63.
        for (int idx = threadIdx.x; idx < PA_KT * 16; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int key = kt + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (key <= kv_hi) {
                size_t off = (size_t)(key % kv_cap) * kv_dim + kv_h * 128 + c * 8;
                kv = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                vv = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
            }
            *reinterpret_cast<uint4*>(Ks + r * PA_KLD + c * 8) = kv;
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) Vt[(c * 8 + j) * PA_VLD + r] = vp[j];
        }
        __syncthreads();

        // S = Q K^T for this warp's 16 rows x 64 keys.
        float sacc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sacc[nt][i] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint16_t* kr = Ks + (nt * 8 + gid) * PA_KLD + ks * 16 + tq * 2;
                uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8)};
                pm_mma_16816(sacc[nt], qa[ks], b);
            }
        }

        // Scale, bias, mask; online softmax per row.
        float tmax[2] = {-1e30f, -1e30f};
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = i >> 1;
                int key = kt + nt * 8 + tq * 2 + (i & 1);
                bool valid = live[row] && key >= lo[row] && key <= pos[row];
                float s = -1e30f;
                if (valid) {
                    s = sacc[nt][i] * attn_scale;
                    int dist = pos[row] - key;
                    if (dist < rel_extent) s += bf16_to_f32(rb[row][dist]);
                    tmax[row] = fmaxf(tmax[row], s);
                }
                sacc[nt][i] = s;
            }
        }
        float alpha[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            tmax[row] = fmaxf(tmax[row], __shfl_xor_sync(0xFFFFFFFFu, tmax[row], 1));
            tmax[row] = fmaxf(tmax[row], __shfl_xor_sync(0xFFFFFFFFu, tmax[row], 2));
            float m_new = fmaxf(mrow[row], tmax[row]);
            alpha[row] = __expf(mrow[row] - m_new);
            mrow[row] = m_new;
            lrow[row] *= alpha[row];
        }
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o[dn][0] *= alpha[0];
            o[dn][1] *= alpha[0];
            o[dn][2] *= alpha[1];
            o[dn][3] *= alpha[1];
        }
        uint32_t pa[8][2];  // P as bf16 pairs: [nt][row]
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = i >> 1;
                p[i] = (sacc[nt][i] > -1e29f) ? __expf(sacc[nt][i] - mrow[row]) : 0.0f;
                lrow[row] += p[i];
            }
            __nv_bfloat162 p01 = __floats2bfloat162_rn(p[0], p[1]);
            __nv_bfloat162 p23 = __floats2bfloat162_rn(p[2], p[3]);
            pa[nt][0] = *reinterpret_cast<uint32_t*>(&p01);
            pa[nt][1] = *reinterpret_cast<uint32_t*>(&p23);
        }

        // O += P V over 4 key chunks of 16.
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            uint32_t a[4] = {pa[2 * kc][0], pa[2 * kc][1], pa[2 * kc + 1][0], pa[2 * kc + 1][1]};
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const uint16_t* vr = Vt + (dn * 8 + gid) * PA_VLD + kc * 16 + tq * 2;
                uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(vr), *reinterpret_cast<const uint32_t*>(vr + 8)};
                pm_mma_16816(o[dn], a, b);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        lrow[row] += __shfl_xor_sync(0xFFFFFFFFu, lrow[row], 1);
        lrow[row] += __shfl_xor_sync(0xFFFFFFFFu, lrow[row], 2);
    }
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        if (!live[row]) continue;
        float inv = lrow[row] > 0.0f ? 1.0f / lrow[row] : 0.0f;
        float* orow = out_f32 + ((size_t)tr[row] * num_q_heads + h) * 128;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            float2 v = make_float2(o[dn][2 * row] * inv, o[dn][2 * row + 1] * inv);
            *reinterpret_cast<float2*>(orow + dn * 8 + tq * 2) = v;
        }
        if (tq == 0) {
            lse_f32[(size_t)tr[row] * num_q_heads + h] = lrow[row] > 0.0f ? mrow[row] + logf(lrow[row]) : -1e30f;
        }
    }
}

// Batched-prefill W2 reduction, parallel over tokens (blockIdx.y): same per-token sum in
// top-k order as moe_w2_reduce_bf16, so results are identical to it.
extern "C" __global__ void moe_w2_reduce_prefill_bf16(
    const float* __restrict__ part_f32,
    int m_tokens,
    int hidden,
    uint16_t* __restrict__ out_bf16
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (row >= hidden || t >= m_tokens) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc += part_f32[(size_t)(t * 8 + k) * hidden + row];
    }
    out_bf16[(size_t)t * hidden + row] = f32_to_bf16(acc);
}

// ---------------------------------------------------------------------------------------
// Dense NVFP4 GEMM for batched prefill (weight-only FP4; BF16 activations):
// out[t][n] = gscale * sum_k x[t][k] * dequant(w)[n][k]. Requires n % 128 == 0, k % 32 == 0.
// Grid: (ceil(m / 64), n / 128), block 256.
// ---------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(PM_THREADS) linear_nvfp4_mma_prefill_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ wscale,
    const float* __restrict__ gscale,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    __shared__ __align__(16) uint16_t As[2][PM_TM * PM_LDS];
    __shared__ __align__(16) uint16_t Bs[2][PM_BN * PM_LDS];
    __shared__ const uint16_t* arow[PM_TM];

    int t0 = blockIdx.x * PM_TM;
    int n0 = blockIdx.y * PM_BN;
    if (threadIdx.x < PM_TM) {
        int t = t0 + threadIdx.x;
        arow[threadIdx.x] = (t < m_tokens) ? x + (size_t)t * k : nullptr;
    }
    __syncthreads();

    float acc[2][4][4];
    pm_zero_acc(acc);
    pm_gemm_mainloop<PM_FMT_NVFP4>(As, Bs, arow, nullptr, x, w, wscale, (size_t)n0, k, acc);

    float gs = gscale[0];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wm = warp & 1;
    int wn = warp >> 1;
    int gid = lane >> 2;
    int tq = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn * 32 + ni * 8 + tq * 2;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int t = t0 + wm * 32 + mi * 16 + gid + hh * 8;
                if (t >= m_tokens) continue;
                size_t o = (size_t)t * n + col;
                out[o] = f32_to_bf16(acc[mi][ni][2 * hh] * gs);
                out[o + 1] = f32_to_bf16(acc[mi][ni][2 * hh + 1] * gs);
            }
        }
    }
}
