#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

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

__device__ __forceinline__ float e2m1_to_f32(uint8_t nibble) {
    int mag = nibble & 0x7u;
    float v = (mag <= 4) ? ((float)mag * 0.5f) : ((mag == 5) ? 3.0f : ((mag == 6) ? 4.0f : 6.0f));
    return (nibble & 0x8u) ? -v : v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t bits) {
    if (bits == 0xFFu) return 0.0f;
    return exp2f((float)((int)bits - 127));
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem_warps) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_warps[warp] = val;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        total = (lane < nwarps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem_warps[0] = total;
    }
    __syncthreads();
    return smem_warps[0];
}

// 0. Async BF16 copy (eliminates host copy_nonoverlapping races & enables CUDA graphs)
extern "C" __global__ void copy_bf16_vec(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// 1. Embedding lookup + RMSNorm (device-pointer tok_id for CUDA Graph capture)
extern "C" __global__ void embed_lookup_bf16(
    const uint16_t* __restrict__ embed_table,
    const uint16_t* __restrict__ norm_w,
    const int* __restrict__ tok_id_ptr,
    int hidden,
    float eps,
    uint16_t* __restrict__ out
) {
    __shared__ float smem[32];
    int tok_id = *tok_id_ptr;
    const uint16_t* row = embed_table + (size_t)tok_id * hidden;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(row[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    float rstd = rsqrtf(sum_sq / (float)hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(row[i]) * rstd * bf16_to_f32(norm_w[i]);
        out[i] = f32_to_bf16(v);
    }
}

// 2. RMSNorm (BF16->BF16, optional gamma)
extern "C" __global__ void rms_norm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int n,
    float eps,
    uint16_t* __restrict__ out
) {
    __shared__ float smem[32];
    int row_idx = blockIdx.x;
    const uint16_t* rx = x + (size_t)row_idx * n;
    uint16_t* ry = out + (size_t)row_idx * n;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = bf16_to_f32(rx[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    float rstd = rsqrtf(sum_sq / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = bf16_to_f32(rx[i]) * rstd;
        if (w != nullptr) v *= bf16_to_f32(w[i]);
        ry[i] = f32_to_bf16(v);
    }
}

// 3. RMSNorm (F32->BF16, optional gamma)
extern "C" __global__ void rms_norm_f32_to_bf16(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    int n,
    float eps,
    uint16_t* __restrict__ out
) {
    __shared__ float smem[32];
    int row_idx = blockIdx.x;
    const float* rx = x + (size_t)row_idx * n;
    uint16_t* ry = out + (size_t)row_idx * n;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = rx[i];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    float rstd = rsqrtf(sum_sq / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = rx[i] * rstd;
        if (w != nullptr) v *= bf16_to_f32(w[i]);
        ry[i] = f32_to_bf16(v);
    }
}

// 4. Block Attention Residuals (up to 16 sources, up to 3 queries)
struct AttnResSources {
    const uint16_t* ptrs[16];
};

extern "C" __global__ void attn_res_f32(
    AttnResSources sources,
    int n_sources,
    const uint16_t* __restrict__ partial_addend,
    const float* __restrict__ queries_scaled,
    int n_queries,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out
) {
    __shared__ float smem[32];
    __shared__ float rstd_s[16];
    __shared__ float logits_s[16][3];

    for (int s = 0; s < n_sources; ++s) {
        const uint16_t* src = sources.ptrs[s];
        bool add = (partial_addend != nullptr && s == n_sources - 1);
        float sum_sq = 0.0f;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            float v = bf16_to_f32(src[i]);
            if (add) v += bf16_to_f32(partial_addend[i]);
            sum_sq += v * v;
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        float rstd = rsqrtf(sum_sq / (float)hidden + eps);
        if (threadIdx.x == 0) rstd_s[s] = rstd;
        __syncthreads();

        for (int q = 0; q < n_queries; ++q) {
            const float* qptr = queries_scaled + (size_t)q * hidden;
            float dot = 0.0f;
            for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
                float v = bf16_to_f32(src[i]);
                if (add) v += bf16_to_f32(partial_addend[i]);
                dot += (v * rstd) * qptr[i];
            }
            dot = block_reduce_sum(dot, smem);
            if (threadIdx.x == 0) logits_s[s][q] = dot;
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        for (int q = 0; q < n_queries; ++q) {
            float mx = -1e30f;
            for (int s = 0; s < n_sources; ++s) {
                mx = fmaxf(mx, logits_s[s][q]);
            }
            float denom = 0.0f;
            for (int s = 0; s < n_sources; ++s) {
                float p = expf(logits_s[s][q] - mx);
                logits_s[s][q] = p;
                denom += p;
            }
            float inv = 1.0f / denom;
            for (int s = 0; s < n_sources; ++s) {
                logits_s[s][q] *= inv;
            }
        }
    }
    __syncthreads();

    for (int q = 0; q < n_queries; ++q) {
        float* oq = out + (size_t)q * hidden;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < n_sources; ++s) {
                float v = bf16_to_f32(sources.ptrs[s][i]);
                if (partial_addend != nullptr && s == n_sources - 1) {
                    v += bf16_to_f32(partial_addend[i]);
                }
                float prob = logits_s[s][q];
                if (normalize_values) prob *= rstd_s[s];
                acc += prob * v;
            }
            oq[i] = acc;
        }
    }
}

// 5. Rank-64 Loop Message Controller
extern "C" __global__ void controller_mix_f32(
    const uint16_t* __restrict__ dest_bf16,
    const float* __restrict__ dest_f32,
    const float* __restrict__ msg_f32,
    const uint16_t* __restrict__ down_w,
    const uint16_t* __restrict__ gain_w,
    const uint16_t* __restrict__ forget_w,
    int hidden,
    int rank,
    float eps,
    float* __restrict__ out_f32
) {
    __shared__ float smem[32];
    __shared__ float dest_rstd_s;
    __shared__ float msg_rstd_s;
    __shared__ uint16_t latent_bf16[64];

    float d_sq = 0.0f;
    float m_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float d = dest_f32 ? dest_f32[i] : bf16_to_f32(dest_bf16[i]);
        float m = msg_f32[i];
        d_sq += d * d;
        m_sq += m * m;
    }
    d_sq = block_reduce_sum(d_sq, smem);
    if (threadIdx.x == 0) dest_rstd_s = rsqrtf(d_sq / (float)hidden + eps);
    __syncthreads();
    m_sq = block_reduce_sum(m_sq, smem);
    if (threadIdx.x == 0) msg_rstd_s = rsqrtf(m_sq / (float)hidden + eps);
    __syncthreads();

    float dr = dest_rstd_s;
    float mr = msg_rstd_s;
    int two_h = 2 * hidden;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    for (int r = warp; r < rank; r += nwarps) {
        const uint16_t* wrow = down_w + (size_t)r * two_h;
        float acc = 0.0f;
        for (int i = lane; i < hidden; i += 32) {
            float d = dest_f32 ? dest_f32[i] : bf16_to_f32(dest_bf16[i]);
            float d_norm = bf16_to_f32(f32_to_bf16(d * dr));
            acc += d_norm * bf16_to_f32(wrow[i]);

            float m_norm = bf16_to_f32(f32_to_bf16(msg_f32[i] * mr));
            acc += m_norm * bf16_to_f32(wrow[hidden + i]);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) latent_bf16[r] = f32_to_bf16(acc);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const uint16_t* grow = gain_w + (size_t)i * rank;
        const uint16_t* frow = forget_w + (size_t)i * rank;
        float g = 0.0f;
        float f = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hval = bf16_to_f32(latent_bf16[r]);
            g += hval * bf16_to_f32(grow[r]);
            f += hval * bf16_to_f32(frow[r]);
        }
        float d = dest_f32 ? dest_f32[i] : bf16_to_f32(dest_bf16[i]);
        float m = msg_f32[i];
        out_f32[i] = (1.0f - tanhf(f)) * d + tanhf(g) * m;
    }
}

// 6. Short Convolutions (4-tap causal, updates [3, D] cache in place)
extern "C" __global__ void sconv_static_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ cache,
    int dim,
    float scale,
    uint16_t* __restrict__ out
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float c0 = bf16_to_f32(cache[0 * dim + d]);
    float c1 = bf16_to_f32(cache[1 * dim + d]);
    float c2 = bf16_to_f32(cache[2 * dim + d]);
    float x_cur = bf16_to_f32(x[d]);
    const uint16_t* w = weight + (size_t)d * 4;
    float acc = bf16_to_f32(w[0]) * c0
              + bf16_to_f32(w[1]) * c1
              + bf16_to_f32(w[2]) * c2
              + bf16_to_f32(w[3]) * x_cur
              + x_cur;
    out[d] = f32_to_bf16(acc * scale);
    cache[0 * dim + d] = f32_to_bf16(c1);
    cache[1 * dim + d] = f32_to_bf16(c2);
    cache[2 * dim + d] = f32_to_bf16(x_cur);
}

extern "C" __global__ void sconv_dynamic_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ static_w,
    const uint16_t* __restrict__ dyn_w,
    uint16_t* __restrict__ cache,
    int dim,
    int head_dim,
    float scale,
    uint16_t* __restrict__ out
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    int h = d / head_dim;
    float c0 = bf16_to_f32(cache[0 * dim + d]);
    float c1 = bf16_to_f32(cache[1 * dim + d]);
    float c2 = bf16_to_f32(cache[2 * dim + d]);
    float x_cur = bf16_to_f32(x[d]);
    const uint16_t* dw = dyn_w + h * 4;
    float w0 = bf16_to_f32(static_w[0 * dim + d]) + bf16_to_f32(dw[0]);
    float w1 = bf16_to_f32(static_w[1 * dim + d]) + bf16_to_f32(dw[1]);
    float w2 = bf16_to_f32(static_w[2 * dim + d]) + bf16_to_f32(dw[2]);
    float w3 = bf16_to_f32(static_w[3 * dim + d]) + bf16_to_f32(dw[3]);
    float acc = w0 * x_cur + w1 * c2 + w2 * c1 + w3 * c0 + x_cur;
    out[d] = f32_to_bf16(acc * scale);
    cache[0 * dim + d] = f32_to_bf16(c1);
    cache[1 * dim + d] = f32_to_bf16(c2);
    cache[2 * dim + d] = f32_to_bf16(x_cur);
}

// 7. Shared-Memory Vectorized GEMV (block = 256 = 8 warps = 8 output rows per CTA)
extern "C" __global__ void linear_bf16_to_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    __shared__ float sx[3072];
    int use_smem = (k <= 3072);
    if (use_smem) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            sx[i] = bf16_to_f32(x[i]);
        }
        __syncthreads();
    }

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n) return;

    const uint16_t* wrow = w + (size_t)warp_id * k;
    float acc = 0.0f;
    if ((k & 7) == 0) {
        int k8 = k >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(wrow);
        if (use_smem) {
            for (int i = lane; i < k8; i += 32) {
                uint4 wv = w8[i];
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                int base = i << 3;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc += sx[base + j] * bf16_to_f32(wp[j]);
                }
            }
        } else {
            const uint4* x8 = reinterpret_cast<const uint4*>(x);
            for (int i = lane; i < k8; i += 32) {
                uint4 xv = x8[i];
                uint4 wv = w8[i];
                const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc += bf16_to_f32(xp[j]) * bf16_to_f32(wp[j]);
                }
            }
        }
    } else {
        for (int i = lane; i < k; i += 32) {
            float xv = use_smem ? sx[i] : bf16_to_f32(x[i]);
            acc += xv * bf16_to_f32(wrow[i]);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[warp_id] = f32_to_bf16(acc);
}

extern "C" __global__ void linear_bf16_to_f32(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int k,
    int n,
    float* __restrict__ out
) {
    __shared__ float sx[3072];
    int use_smem = (k <= 3072);
    if (use_smem) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            sx[i] = bf16_to_f32(x[i]);
        }
        __syncthreads();
    }

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n) return;

    const uint16_t* wrow = w + (size_t)warp_id * k;
    float acc = 0.0f;
    if ((k & 7) == 0) {
        int k8 = k >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(wrow);
        if (use_smem) {
            for (int i = lane; i < k8; i += 32) {
                uint4 wv = w8[i];
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                int base = i << 3;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc += sx[base + j] * bf16_to_f32(wp[j]);
                }
            }
        } else {
            const uint4* x8 = reinterpret_cast<const uint4*>(x);
            for (int i = lane; i < k8; i += 32) {
                uint4 xv = x8[i];
                uint4 wv = w8[i];
                const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc += bf16_to_f32(xp[j]) * bf16_to_f32(wp[j]);
                }
            }
        }
    } else {
        for (int i = lane; i < k; i += 32) {
            float xv = use_smem ? sx[i] : bf16_to_f32(x[i]);
            acc += xv * bf16_to_f32(wrow[i]);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[warp_id] = acc;
}

// 8. Rel logits projection: [H, d_rel] @ [d_rel, rel_extent] -> [H, rel_extent]
extern "C" __global__ void rel_logits_proj_bf16(
    const uint16_t* __restrict__ r,
    const uint16_t* __restrict__ proj,
    int n_heads,
    int d_rel,
    int rel_extent,
    uint16_t* __restrict__ out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads * rel_extent;
    if (idx >= total) return;
    int h = idx / rel_extent;
    int e = idx % rel_extent;
    const uint16_t* rh = r + h * d_rel;
    float acc = 0.0f;
    for (int d = 0; d < d_rel; ++d) {
        acc += bf16_to_f32(rh[d]) * bf16_to_f32(proj[d * rel_extent + e]);
    }
    out[idx] = f32_to_bf16(acc);
}

// 9. QK L2 Clip (device-pointer pos_ptr for CUDA Graph capture)
extern "C" __global__ void qk_l2_clip_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ scale,
    int n_heads,
    int head_dim,
    float threshold,
    float eps,
    const int* __restrict__ pos_ptr,
    int is_global,
    int n_floor,
    float alpha
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int lane = threadIdx.x & 31;
    uint16_t* xh = x + h * head_dim;
    const uint16_t* sh = scale ? (scale + h * head_dim) : nullptr;
    float sum_sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float out_scale = 1.0f;
    if (is_global && pos_ptr != nullptr) {
        float ratio = fmaxf((float)(*pos_ptr + 1) / (float)n_floor, 1.0f);
        out_scale = 1.0f + alpha * logf(ratio);
    }
    float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrtf(sum_sq)) : 0.0f;
    float clip = fminf(1.0f, threshold / (norm + eps)) * out_scale;
    clip = __shfl_sync(0xFFFFFFFFu, clip, 0);
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]) * clip;
        if (sh) v *= bf16_to_f32(sh[i]);
        xh[i] = f32_to_bf16(v);
    }
}

// 10. KV cache write (device-pointer pos_ptr)
extern "C" __global__ void kv_cache_write_bf16(
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int* __restrict__ pos_ptr,
    int kv_dim,
    int kv_cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    int pos = *pos_ptr;
    int slot = pos % kv_cap;
    size_t off = (size_t)slot * kv_dim + i;
    k_cache[off] = k[i];
    v_cache[off] = v[i];
}

// 11. Causal GQA Attention (device-pointer pos_ptr, 1 warp per Q head, head_dim = 128)
extern "C" __global__ void attention_gqa_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ pos_ptr,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int window_size,
    int kv_cap,
    float attn_scale,
    float* __restrict__ out_f32,
    float* __restrict__ lse_f32
) {
    int h = blockIdx.x;
    if (h >= num_q_heads) return;
    int pos = *pos_ptr;
    int lane = threadIdx.x & 31;
    int kv_h = h / (num_q_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;

    const uint16_t* qh = q + h * head_dim;
    const uint16_t* rbh = rel_bias + h * rel_extent;

    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? (bf16_to_f32(qh[d]) * attn_scale) : 0.0f;
    }

    int kv_start = (window_size > 0 && pos >= window_size) ? (pos - window_size + 1) : 0;
    float m = -1e30f;
    float l = 0.0f;

    for (int t = kv_start; t <= pos; ++t) {
        int slot = t % kv_cap;
        const uint16_t* kt = k_cache + (size_t)slot * kv_dim + kv_h * head_dim;
        const uint16_t* vt = v_cache + (size_t)slot * kv_dim + kv_h * head_dim;

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < head_dim) dot += q_reg[j] * bf16_to_f32(kt[d]);
        }
        dot = warp_reduce_sum(dot);
        int dist = pos - t;
        if (lane == 0 && dist >= 0 && dist < rel_extent) {
            dot += bf16_to_f32(rbh[dist]);
        }
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            float vv = (d < head_dim) ? bf16_to_f32(vt[d]) : 0.0f;
            acc[j] = acc[j] * alpha + p * vv;
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out_f32 + h * head_dim;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = lane + j * 32;
        if (d < head_dim) oh[d] = acc[j] * inv_l;
    }
    if (lane == 0) lse_f32[h] = m + logf(l);
}

// 12. Gate & Sink epilogue
extern "C" __global__ void gate_sink_bf16(
    const float* __restrict__ attn_out,
    const uint16_t* __restrict__ gate,
    const float* __restrict__ lse,
    const uint16_t* __restrict__ sinks,
    int num_heads,
    int head_dim,
    uint16_t* __restrict__ out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_heads * head_dim;
    if (idx >= total) return;
    int h = idx / head_dim;
    float val = attn_out[idx]
              * sigmoidf(bf16_to_f32(gate[idx]))
              * sigmoidf(lse[h] - bf16_to_f32(sinks[h]));
    out[idx] = f32_to_bf16(val);
}

// 13. MoE Top-8-of-128 Router
extern "C" __global__ void moe_route_topk8_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int num_experts,
    float route_scale,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float scores[8];
    for (int k = 0; k < 8; ++k) scores[k] = -1e30f;

    for (int e = 0; e < num_experts; ++e) {
        float s = sigmoidf(logits[e]) + (bias ? bias[e] : 0.0f);
        if (s > scores[7]) {
            int pos = 7;
            while (pos > 0 && s > scores[pos - 1]) {
                scores[pos] = scores[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            scores[pos] = s;
            ids[pos] = e;
        }
    }

    float log_probs[8];
    float max_lp = -1e30f;
    for (int k = 0; k < 8; ++k) {
        float lg = logits[ids[k]];
        float lp = fminf(lg, 0.0f) - log1pf(expf(-fabsf(lg)));
        log_probs[k] = lp;
        max_lp = fmaxf(max_lp, lp);
    }
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) {
        total += expf(log_probs[k] - max_lp);
    }
    float log_denom = max_lp + logf(total);
    for (int k = 0; k < 8; ++k) {
        topk_ids[k] = ids[k];
        topk_weights[k] = expf(log_probs[k] - log_denom) * route_scale;
    }
}

// 14a. NVFP4 MoE Stage 1 (shared sx + uint2 loads, block = 256 = 8 warps)
extern "C" __global__ void moe_nvfp4_w13_swiglu_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_outer_denom,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    __shared__ float sx[2304];
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        sx[i] = bf16_to_f32(x[i]);
    }
    __syncthreads();

    int slot = blockIdx.y;
    int e = topk_ids[slot];
    float gamma = topk_weights[slot];

    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= inter) return;

    int k_packed = hidden >> 1;
    int k_blocks = hidden >> 4;
    float global_scale = w13_amax[e] / w13_outer_denom[0];

    size_t row_g = (size_t)e * (2 * inter) + (2 * warp);
    size_t row_u = row_g + 1;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_weight + row_g * k_packed);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_weight + row_u * k_packed);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + row_u * k_blocks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        float scale_g = fp8_e4m3_to_f32(sg[b]) * global_scale;
        float scale_u = fp8_e4m3_to_f32(su[b]) * global_scale;
        uint2 vg = wg2[b];
        uint2 vu = wu2[b];
        const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
        const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);
        int base = b << 4;
        float pg = 0.0f;
        float pu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t bg = wgb[j];
            uint8_t bu = wub[j];
            float x0 = sx[base + 2 * j];
            float x1 = sx[base + 2 * j + 1];
            pg += x0 * e2m1_to_f32(bg & 0xFu) + x1 * e2m1_to_f32(bg >> 4);
            pu += x0 * e2m1_to_f32(bu & 0xFu) + x1 * e2m1_to_f32(bu >> 4);
        }
        acc_g += pg * scale_g;
        acc_u += pu * scale_u;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
            const uint16_t* dgu = delta_gu + (size_t)slot * 2 * inter;
            acc_g += bf16_to_f32(dgu[warp]);
            acc_u += bf16_to_f32(dgu[inter + warp]);
        }
        float sig = sigmoidf(acc_g);
        float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(acc_g / gate_cap)) : acc_g;
        float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(acc_u / up_cap)) : acc_u;
        act_out[(size_t)slot * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gamma);
    }
}

// 14b. NVFP4 MoE Stage 2: Fused 8-expert W2 reduction -> BF16 (zero atomics!)
extern "C" __global__ void moe_nvfp4_w2_bf16(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_outer_denom,
    const int* __restrict__ topk_ids,
    int hidden,
    int inter,
    uint16_t* __restrict__ out_bf16
) {
    __shared__ float sx[1152];
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int valid_row = (warp < hidden);

    int k_packed = inter >> 1;
    int k_blocks = inter >> 4;
    float denom = w2_outer_denom[0];
    float total_acc = 0.0f;

    for (int slot = 0; slot < 8; ++slot) {
        const uint16_t* x_slot = act + (size_t)slot * inter;
        for (int i = threadIdx.x; i < inter; i += blockDim.x) {
            sx[i] = bf16_to_f32(x_slot[i]);
        }
        __syncthreads();

        if (valid_row) {
            int e = topk_ids[slot];
            float global_scale = w2_amax[e] / denom;
            size_t row = (size_t)e * hidden + warp;
            const uint2* w2_row = reinterpret_cast<const uint2*>(w2_weight + row * k_packed);
            const uint8_t* s = w2_scale + row * k_blocks;
            float acc = 0.0f;
            for (int b = lane; b < k_blocks; b += 32) {
                float sc = fp8_e4m3_to_f32(s[b]) * global_scale;
                uint2 vw = w2_row[b];
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
                int base = b << 4;
                float p = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = wb[j];
                    p += sx[base + 2 * j] * e2m1_to_f32(byte & 0xFu)
                       + sx[base + 2 * j + 1] * e2m1_to_f32(byte >> 4);
                }
                acc += p * sc;
            }
            total_acc += warp_reduce_sum(acc);
        }
        __syncthreads();
    }

    if (valid_row && lane == 0) {
        out_bf16[warp] = f32_to_bf16(total_acc);
    }
}

// 15a. MXFP8 MoE Stage 1 (shared sx + uint4 loads, block = 256 = 8 warps)
extern "C" __global__ void moe_mxfp8_w13_swiglu_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    __shared__ float sx[2304];
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        sx[i] = bf16_to_f32(x[i]);
    }
    __syncthreads();

    int slot = blockIdx.y;
    int e = topk_ids[slot];
    float gamma = topk_weights[slot];

    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= inter) return;

    int k_blocks = hidden >> 5;
    size_t row_g = (size_t)e * (2 * inter) + (2 * warp);
    size_t row_u = row_g + 1;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * hidden);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + row_u * hidden);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + row_u * k_blocks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        float scale_g = ue8m0_to_f32(sg[b]);
        float scale_u = ue8m0_to_f32(su[b]);
        float pg = 0.0f;
        float pu = 0.0f;
        for (int half = 0; half < 2; ++half) {
            uint4 vg = wg4[b * 2 + half];
            uint4 vu = wu4[b * 2 + half];
            const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
            const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);
            int base = b * 32 + half * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float xv = sx[base + j];
                pg += xv * fp8_e4m3_to_f32(wgb[j]);
                pu += xv * fp8_e4m3_to_f32(wub[j]);
            }
        }
        acc_g += pg * scale_g;
        acc_u += pu * scale_u;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
            const uint16_t* dgu = delta_gu + (size_t)slot * 2 * inter;
            acc_g += bf16_to_f32(dgu[warp]);
            acc_u += bf16_to_f32(dgu[inter + warp]);
        }
        float sig = sigmoidf(acc_g);
        float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(acc_g / gate_cap)) : acc_g;
        float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(acc_u / up_cap)) : acc_u;
        act_out[(size_t)slot * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gamma);
    }
}

// 15b. MXFP8 MoE Stage 2: Fused 8-expert W2 reduction -> BF16 (zero atomics!)
extern "C" __global__ void moe_mxfp8_w2_bf16(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const int* __restrict__ topk_ids,
    int hidden,
    int inter,
    uint16_t* __restrict__ out_bf16
) {
    __shared__ float sx[1152];
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int valid_row = (warp < hidden);

    int k_blocks = inter >> 5;
    float total_acc = 0.0f;

    for (int slot = 0; slot < 8; ++slot) {
        const uint16_t* x_slot = act + (size_t)slot * inter;
        for (int i = threadIdx.x; i < inter; i += blockDim.x) {
            sx[i] = bf16_to_f32(x_slot[i]);
        }
        __syncthreads();

        if (valid_row) {
            int e = topk_ids[slot];
            size_t row = (size_t)e * hidden + warp;
            const uint4* w4 = reinterpret_cast<const uint4*>(w2_weight + row * inter);
            const uint8_t* s = w2_scale + row * k_blocks;
            float acc = 0.0f;
            for (int b = lane; b < k_blocks; b += 32) {
                float sc = ue8m0_to_f32(s[b]);
                float p = 0.0f;
                for (int half = 0; half < 2; ++half) {
                    uint4 vw = w4[b * 2 + half];
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
                    int base = b * 32 + half * 16;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        p += sx[base + j] * fp8_e4m3_to_f32(wb[j]);
                    }
                }
                acc += p * sc;
            }
            total_acc += warp_reduce_sum(acc);
        }
        __syncthreads();
    }

    if (valid_row && lane == 0) {
        out_bf16[warp] = f32_to_bf16(total_acc);
    }
}

// 16. Residual Adds
extern "C" __global__ void residual_add2_bf16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    int n,
    uint16_t* __restrict__ dst
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
}

extern "C" __global__ void residual_add3_bf16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ c,
    int n,
    uint16_t* __restrict__ dst
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]) + bf16_to_f32(c[i]));
}

// 17. Final Logit Softcapping & Unpadded Vocab Masking
extern "C" __global__ void softcap_mask_f32(
    float* __restrict__ logits,
    int vocab_size,
    int unpadded_vocab_size,
    float softcap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) return;
    if (i >= unpadded_vocab_size) {
        logits[i] = -INFINITY;
    } else if (softcap > 0.0f) {
        logits[i] = softcap * tanhf(logits[i] / softcap);
    }
}

// ============================================================================
// Batched M=1..8 Verification Kernels
// ============================================================================

extern "C" __global__ void embed_lookup_batch_bf16(
    const uint16_t* __restrict__ embed_table,
    const uint16_t* __restrict__ norm_w,
    const int* __restrict__ tok_ids,
    int hidden,
    float eps,
    uint16_t* __restrict__ out
) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    int tok_id = tok_ids[t];
    const uint16_t* row = embed_table + (size_t)tok_id * hidden;
    uint16_t* orow = out + (size_t)t * hidden;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(row[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    float rstd = rsqrtf(sum_sq / (float)hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(row[i]) * rstd * bf16_to_f32(norm_w[i]);
        orow[i] = f32_to_bf16(v);
    }
}

extern "C" __global__ void attn_res_batch_f32(
    AttnResSources sources,
    int n_sources,
    const uint16_t* __restrict__ partial_addend,
    const float* __restrict__ queries_scaled,
    int n_queries,
    int m_tokens,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out
) {
    __shared__ float smem[32];
    __shared__ float rstd_s[16];
    __shared__ float logits_s[16][3];
    int t = blockIdx.x;
    size_t tok_off = (size_t)t * hidden;

    for (int s = 0; s < n_sources; ++s) {
        const uint16_t* src = sources.ptrs[s] + tok_off;
        bool add = (partial_addend != nullptr && s == n_sources - 1);
        const uint16_t* add_ptr = add ? (partial_addend + tok_off) : nullptr;
        float sum_sq = 0.0f;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            float v = bf16_to_f32(src[i]);
            if (add) v += bf16_to_f32(add_ptr[i]);
            sum_sq += v * v;
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        float rstd = rsqrtf(sum_sq / (float)hidden + eps);
        if (threadIdx.x == 0) rstd_s[s] = rstd;
        __syncthreads();

        for (int q = 0; q < n_queries; ++q) {
            const float* qptr = queries_scaled + (size_t)q * hidden;
            float dot = 0.0f;
            for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
                float v = bf16_to_f32(src[i]);
                if (add) v += bf16_to_f32(add_ptr[i]);
                dot += (v * rstd) * qptr[i];
            }
            dot = block_reduce_sum(dot, smem);
            if (threadIdx.x == 0) logits_s[s][q] = dot;
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        for (int q = 0; q < n_queries; ++q) {
            float mx = -1e30f;
            for (int s = 0; s < n_sources; ++s) mx = fmaxf(mx, logits_s[s][q]);
            float denom = 0.0f;
            for (int s = 0; s < n_sources; ++s) {
                float p = expf(logits_s[s][q] - mx);
                logits_s[s][q] = p;
                denom += p;
            }
            float inv = 1.0f / denom;
            for (int s = 0; s < n_sources; ++s) logits_s[s][q] *= inv;
        }
    }
    __syncthreads();

    for (int q = 0; q < n_queries; ++q) {
        float* oq = out + ((size_t)q * m_tokens + t) * hidden;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < n_sources; ++s) {
                float v = bf16_to_f32(sources.ptrs[s][tok_off + i]);
                if (partial_addend != nullptr && s == n_sources - 1) {
                    v += bf16_to_f32(partial_addend[tok_off + i]);
                }
                float prob = logits_s[s][q];
                if (normalize_values) prob *= rstd_s[s];
                acc += prob * v;
            }
            oq[i] = acc;
        }
    }
}

extern "C" __global__ void controller_mix_batch_f32(
    const uint16_t* __restrict__ dest_bf16,
    const float* __restrict__ dest_f32,
    const float* __restrict__ msg_f32,
    const uint16_t* __restrict__ down_w,
    const uint16_t* __restrict__ gain_w,
    const uint16_t* __restrict__ forget_w,
    int hidden,
    int rank,
    float eps,
    float* __restrict__ out_f32
) {
    __shared__ float smem[32];
    __shared__ float dest_rstd_s;
    __shared__ float msg_rstd_s;
    __shared__ uint16_t latent_bf16[64];

    int t = blockIdx.x;
    size_t off = (size_t)t * hidden;
    const uint16_t* db = dest_bf16 ? (dest_bf16 + off) : nullptr;
    const float* df = dest_f32 ? (dest_f32 + off) : nullptr;
    const float* mf = msg_f32 + off;
    float* of = out_f32 + off;

    float d_sq = 0.0f;
    float m_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float d = df ? df[i] : bf16_to_f32(db[i]);
        float m = mf[i];
        d_sq += d * d;
        m_sq += m * m;
    }
    d_sq = block_reduce_sum(d_sq, smem);
    if (threadIdx.x == 0) dest_rstd_s = rsqrtf(d_sq / (float)hidden + eps);
    __syncthreads();
    m_sq = block_reduce_sum(m_sq, smem);
    if (threadIdx.x == 0) msg_rstd_s = rsqrtf(m_sq / (float)hidden + eps);
    __syncthreads();

    float dr = dest_rstd_s;
    float mr = msg_rstd_s;
    int two_h = 2 * hidden;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    for (int r = warp; r < rank; r += nwarps) {
        const uint16_t* wrow = down_w + (size_t)r * two_h;
        float acc = 0.0f;
        for (int i = lane; i < hidden; i += 32) {
            float d = df ? df[i] : bf16_to_f32(db[i]);
            float d_norm = bf16_to_f32(f32_to_bf16(d * dr));
            acc += d_norm * bf16_to_f32(wrow[i]);

            float m_norm = bf16_to_f32(f32_to_bf16(mf[i] * mr));
            acc += m_norm * bf16_to_f32(wrow[hidden + i]);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) latent_bf16[r] = f32_to_bf16(acc);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const uint16_t* grow = gain_w + (size_t)i * rank;
        const uint16_t* frow = forget_w + (size_t)i * rank;
        float g = 0.0f;
        float f = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hval = bf16_to_f32(latent_bf16[r]);
            g += hval * bf16_to_f32(grow[r]);
            f += hval * bf16_to_f32(frow[r]);
        }
        float d = df ? df[i] : bf16_to_f32(db[i]);
        float m = mf[i];
        of[i] = (1.0f - tanhf(f)) * d + tanhf(g) * m;
    }
}

extern "C" __global__ void controller_mix_norm_batch_bf16(
    const uint16_t* __restrict__ dest_bf16,
    const float* __restrict__ dest_f32,
    const float* __restrict__ msg_f32,
    int hidden,
    float eps,
    uint16_t* __restrict__ concat_norm_bf16
) {
    __shared__ float smem[32];
    __shared__ float dest_rstd_s;
    __shared__ float msg_rstd_s;

    int t = blockIdx.x;
    size_t off = (size_t)t * hidden;
    const uint16_t* db = dest_bf16 ? (dest_bf16 + off) : nullptr;
    const float* df = dest_f32 ? (dest_f32 + off) : nullptr;
    const float* mf = msg_f32 + off;
    uint16_t* out = concat_norm_bf16 + (size_t)t * (2 * hidden);

    float d_sq = 0.0f;
    float m_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float d = df ? df[i] : bf16_to_f32(db[i]);
        float m = mf[i];
        d_sq += d * d;
        m_sq += m * m;
    }
    d_sq = block_reduce_sum(d_sq, smem);
    if (threadIdx.x == 0) dest_rstd_s = rsqrtf(d_sq / (float)hidden + eps);
    __syncthreads();
    m_sq = block_reduce_sum(m_sq, smem);
    if (threadIdx.x == 0) msg_rstd_s = rsqrtf(m_sq / (float)hidden + eps);
    __syncthreads();

    float dr = dest_rstd_s;
    float mr = msg_rstd_s;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float d = df ? df[i] : bf16_to_f32(db[i]);
        out[i] = f32_to_bf16(d * dr);
        out[hidden + i] = f32_to_bf16(mf[i] * mr);
    }
}

extern "C" __global__ void controller_mix_apply_batch_f32(
    const uint16_t* __restrict__ dest_bf16,
    const float* __restrict__ dest_f32,
    const float* __restrict__ msg_f32,
    const uint16_t* __restrict__ latent_bf16,
    const uint16_t* __restrict__ gain_w,
    const uint16_t* __restrict__ forget_w,
    int m_tokens,
    int hidden,
    int rank,
    float* __restrict__ out_f32
) {
    __shared__ float slat[8][64];
    // Token tiles of 8 on blockIdx.y (batched prefill); per-token arithmetic unchanged.
    int t0 = blockIdx.y * 8;
    int mt = min(8, m_tokens - t0);
    if (mt <= 0) return;
    int total_lat = mt * rank;
    for (int idx = threadIdx.x; idx < total_lat; idx += blockDim.x) {
        slat[idx / rank][idx % rank] = bf16_to_f32(latent_bf16[(size_t)t0 * rank + idx]);
    }
    __syncthreads();

    int i = blockIdx.x * 32 + (threadIdx.x >> 3);
    int sub = threadIdx.x & 7;
    if (i >= hidden) return;

    const uint4* g8 = reinterpret_cast<const uint4*>(gain_w + (size_t)i * rank);
    const uint4* f8 = reinterpret_cast<const uint4*>(forget_w + (size_t)i * rank);
    int r8 = rank >> 3;

    float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float f_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = sub; b < r8; b += 8) {
        uint4 gv = __ldg(&g8[b]);
        uint4 fv = __ldg(&f8[b]);
        const __nv_bfloat162* gp2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* fp2 = reinterpret_cast<const __nv_bfloat162*>(&fv);
        float2 gf0 = __bfloat1622float2(gp2[0]);
        float2 gf1 = __bfloat1622float2(gp2[1]);
        float2 gf2 = __bfloat1622float2(gp2[2]);
        float2 gf3 = __bfloat1622float2(gp2[3]);
        float2 ff0 = __bfloat1622float2(fp2[0]);
        float2 ff1 = __bfloat1622float2(fp2[1]);
        float2 ff2 = __bfloat1622float2(fp2[2]);
        float2 ff3 = __bfloat1622float2(fp2[3]);
        int base = b << 3;
        for (int t = 0; t < mt; ++t) {
            const float* lt = slat[t] + base;
            g_acc[t] += lt[0] * gf0.x + lt[1] * gf0.y + lt[2] * gf1.x + lt[3] * gf1.y
                      + lt[4] * gf2.x + lt[5] * gf2.y + lt[6] * gf3.x + lt[7] * gf3.y;
            f_acc[t] += lt[0] * ff0.x + lt[1] * ff0.y + lt[2] * ff1.x + lt[3] * ff1.y
                      + lt[4] * ff2.x + lt[5] * ff2.y + lt[6] * ff3.x + lt[7] * ff3.y;
        }
    }

    for (int t = 0; t < mt; ++t) {
        float g = g_acc[t];
        float f = f_acc[t];
        g += __shfl_down_sync(0xFFFFFFFFu, g, 4);
        g += __shfl_down_sync(0xFFFFFFFFu, g, 2);
        g += __shfl_down_sync(0xFFFFFFFFu, g, 1);
        f += __shfl_down_sync(0xFFFFFFFFu, f, 4);
        f += __shfl_down_sync(0xFFFFFFFFu, f, 2);
        f += __shfl_down_sync(0xFFFFFFFFu, f, 1);
        if (sub == 0) {
            size_t off = (size_t)(t0 + t) * hidden + i;
            float d = dest_f32 ? dest_f32[off] : bf16_to_f32(dest_bf16[off]);
            float m = msg_f32[off];
            out_f32[off] = (1.0f - tanhf(f)) * d + tanhf(g) * m;
        }
    }
}

extern "C" __global__ void sconv_static_batch_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ cache,
    int m_tokens,
    int dim,
    float scale,
    uint16_t* __restrict__ out,
    uint16_t* __restrict__ saved_caches
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float c0 = bf16_to_f32(cache[0 * dim + d]);
    float c1 = bf16_to_f32(cache[1 * dim + d]);
    float c2 = bf16_to_f32(cache[2 * dim + d]);
    const uint16_t* w = weight + (size_t)d * 4;
    float w0 = bf16_to_f32(w[0]);
    float w1 = bf16_to_f32(w[1]);
    float w2 = bf16_to_f32(w[2]);
    float w3 = bf16_to_f32(w[3]);

    for (int t = 0; t < m_tokens; ++t) {
        float x_cur = bf16_to_f32(x[(size_t)t * dim + d]);
        float acc = w0 * c0 + w1 * c1 + w2 * c2 + w3 * x_cur + x_cur;
        out[(size_t)t * dim + d] = f32_to_bf16(acc * scale);
        c0 = c1;
        c1 = c2;
        c2 = x_cur;
        uint16_t* sc = saved_caches + (size_t)t * 3 * dim;
        sc[0 * dim + d] = f32_to_bf16(c0);
        sc[1 * dim + d] = f32_to_bf16(c1);
        sc[2 * dim + d] = f32_to_bf16(c2);
    }
}

extern "C" __global__ void sconv_dynamic_batch_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ static_w,
    const uint16_t* __restrict__ dyn_w,
    const uint16_t* __restrict__ cache,
    int m_tokens,
    int dim,
    int head_dim,
    float scale,
    uint16_t* __restrict__ out,
    uint16_t* __restrict__ saved_caches
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    int h = d / head_dim;
    int n_heads = dim / head_dim;
    float c0 = bf16_to_f32(cache[0 * dim + d]);
    float c1 = bf16_to_f32(cache[1 * dim + d]);
    float c2 = bf16_to_f32(cache[2 * dim + d]);
    float sw0 = bf16_to_f32(static_w[0 * dim + d]);
    float sw1 = bf16_to_f32(static_w[1 * dim + d]);
    float sw2 = bf16_to_f32(static_w[2 * dim + d]);
    float sw3 = bf16_to_f32(static_w[3 * dim + d]);

    for (int t = 0; t < m_tokens; ++t) {
        float x_cur = bf16_to_f32(x[(size_t)t * dim + d]);
        const uint16_t* dw = dyn_w + ((size_t)t * n_heads + h) * 4;
        float w0 = sw0 + bf16_to_f32(dw[0]);
        float w1 = sw1 + bf16_to_f32(dw[1]);
        float w2 = sw2 + bf16_to_f32(dw[2]);
        float w3 = sw3 + bf16_to_f32(dw[3]);
        float acc = w0 * x_cur + w1 * c2 + w2 * c1 + w3 * c0 + x_cur;
        out[(size_t)t * dim + d] = f32_to_bf16(acc * scale);
        c0 = c1;
        c1 = c2;
        c2 = x_cur;
        uint16_t* sc = saved_caches + (size_t)t * 3 * dim;
        sc[0 * dim + d] = f32_to_bf16(c0);
        sc[1 * dim + d] = f32_to_bf16(c1);
        sc[2 * dim + d] = f32_to_bf16(c2);
    }
}

// Batched-prefill short convs (M > 8): same per-token arithmetic as the *_batch kernels;
// only the final conv state is kept, written in place (no per-token save slots).
// A time tile needs only the three input rows immediately before it. Tile zero
// alone reads/writes the carried state; all other tiles read immutable input.
static constexpr int SCONV_TILE = 8;
__device__ __forceinline__ void sconv_prefill_commit(
    const uint16_t* x, uint16_t* cache, int m_tokens, int dim, int d
) {
    if (blockIdx.y == 0) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            cache[i * dim + d] = f32_to_bf16(bf16_to_f32(x[(size_t)(m_tokens - 3 + i) * dim + d]));
        }
    }
}

extern "C" __global__ void sconv_static_prefill_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__ cache,
    int m_tokens,
    int dim,
    float scale,
    uint16_t* __restrict__ out,
    uint16_t* __restrict__ saved_caches
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    int start = blockIdx.y * SCONV_TILE;
    const uint16_t* history = start == 0 ? cache : x + (size_t)(start - 3) * dim;
    float c0 = bf16_to_f32(history[d]);
    float c1 = bf16_to_f32(history[dim + d]);
    float c2 = bf16_to_f32(history[2 * dim + d]);
    const uint16_t* w = weight + (size_t)d * 4;
    float w0 = bf16_to_f32(w[0]);
    float w1 = bf16_to_f32(w[1]);
    float w2 = bf16_to_f32(w[2]);
    float w3 = bf16_to_f32(w[3]);

    // The final tile also covers the remainder if the host capped grid.y.
    int end = blockIdx.y + 1 == gridDim.y ? m_tokens : start + SCONV_TILE;
    for (int t = start; t < end; ++t) {
        float x_cur = bf16_to_f32(x[(size_t)t * dim + d]);
        float acc = w0 * c0 + w1 * c1 + w2 * c2 + w3 * x_cur + x_cur;
        out[(size_t)t * dim + d] = f32_to_bf16(acc * scale);
        c0 = c1;
        c1 = c2;
        c2 = x_cur;
    }
    (void)saved_caches;
    sconv_prefill_commit(x, cache, m_tokens, dim, d);
}

extern "C" __global__ void sconv_dynamic_prefill_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ static_w,
    const uint16_t* __restrict__ dyn_w,
    uint16_t* __restrict__ cache,
    int m_tokens,
    int dim,
    int head_dim,
    float scale,
    uint16_t* __restrict__ out,
    uint16_t* __restrict__ saved_caches
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    int h = d / head_dim;
    int n_heads = dim / head_dim;
    int start = blockIdx.y * SCONV_TILE;
    const uint16_t* history = start == 0 ? cache : x + (size_t)(start - 3) * dim;
    float c0 = bf16_to_f32(history[d]);
    float c1 = bf16_to_f32(history[dim + d]);
    float c2 = bf16_to_f32(history[2 * dim + d]);
    float sw0 = bf16_to_f32(static_w[0 * dim + d]);
    float sw1 = bf16_to_f32(static_w[1 * dim + d]);
    float sw2 = bf16_to_f32(static_w[2 * dim + d]);
    float sw3 = bf16_to_f32(static_w[3 * dim + d]);

    int end = blockIdx.y + 1 == gridDim.y ? m_tokens : start + SCONV_TILE;
    for (int t = start; t < end; ++t) {
        float x_cur = bf16_to_f32(x[(size_t)t * dim + d]);
        const uint16_t* dw = dyn_w + ((size_t)t * n_heads + h) * 4;
        float w0 = sw0 + bf16_to_f32(dw[0]);
        float w1 = sw1 + bf16_to_f32(dw[1]);
        float w2 = sw2 + bf16_to_f32(dw[2]);
        float w3 = sw3 + bf16_to_f32(dw[3]);
        float acc = w0 * x_cur + w1 * c2 + w2 * c1 + w3 * c0 + x_cur;
        out[(size_t)t * dim + d] = f32_to_bf16(acc * scale);
        c0 = c1;
        c1 = c2;
        c2 = x_cur;
    }
    (void)saved_caches;
    sconv_prefill_commit(x, cache, m_tokens, dim, d);
}

// Batched GEMM (M <= 8) using sm_121a Tensor Core mma.sync.aligned.m16n8k16.
// Grid: (ceil(N / 128), 1, 1), Block: (256, 1, 1) -> 8 warps/CTA, 16 output rows/warp.
template <bool OUT_F32, typename OutT>
__device__ __forceinline__ void linear_bf16_batched_mma_impl(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    OutT* __restrict__ out
) {
    int cta_row = blockIdx.x * 128;
    int warp_in_cta = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    if ((k & 15) == 0) {
        int warp_row = cta_row + warp_in_cta * 16;
        if (warp_row >= n) return;

        int group_id = lane >> 2;        // 0..7
        int tid_in_group = lane & 3;    // 0..3

        int row0 = warp_row + group_id;
        int row1 = row0 + 8;
        const uint16_t* w0 = (row0 < n) ? (w + (size_t)row0 * k) : nullptr;
        const uint16_t* w1 = (row1 < n) ? (w + (size_t)row1 * k) : nullptr;

        const uint16_t* x_tok = (group_id < m_tokens) ? (x + (size_t)group_id * k) : nullptr;

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        int a_col0 = tid_in_group * 2;
        int a_col1 = a_col0 + 8;

        for (int kk = 0; kk < k; kk += 16) {
            uint32_t a0 = w0 ? *reinterpret_cast<const uint32_t*>(w0 + kk + a_col0) : 0u;
            uint32_t a1 = w1 ? *reinterpret_cast<const uint32_t*>(w1 + kk + a_col0) : 0u;
            uint32_t a2 = w0 ? *reinterpret_cast<const uint32_t*>(w0 + kk + a_col1) : 0u;
            uint32_t a3 = w1 ? *reinterpret_cast<const uint32_t*>(w1 + kk + a_col1) : 0u;

            uint32_t b0 = x_tok ? *reinterpret_cast<const uint32_t*>(x_tok + kk + a_col0) : 0u;
            uint32_t b1 = x_tok ? *reinterpret_cast<const uint32_t*>(x_tok + kk + a_col1) : 0u;

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        int t0 = tid_in_group * 2;
        int t1 = t0 + 1;
        if (row0 < n) {
            if (t0 < m_tokens) {
                if constexpr (OUT_F32) out[(size_t)t0 * n + row0] = c0;
                else out[(size_t)t0 * n + row0] = f32_to_bf16(c0);
            }
            if (t1 < m_tokens) {
                if constexpr (OUT_F32) out[(size_t)t1 * n + row0] = c1;
                else out[(size_t)t1 * n + row0] = f32_to_bf16(c1);
            }
        }
        if (row1 < n) {
            if (t0 < m_tokens) {
                if constexpr (OUT_F32) out[(size_t)t0 * n + row1] = c2;
                else out[(size_t)t0 * n + row1] = f32_to_bf16(c2);
            }
            if (t1 < m_tokens) {
                if constexpr (OUT_F32) out[(size_t)t1 * n + row1] = c3;
                else out[(size_t)t1 * n + row1] = f32_to_bf16(c3);
            }
        }
    } else {
        int end_row = min(cta_row + 128, n);
        for (int row = cta_row + warp_in_cta; row < end_row; row += 8) {
            const uint16_t* wrow = w + (size_t)row * k;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = lane; i < k; i += 32) {
                float wf = bf16_to_f32(__ldg(&wrow[i]));
                for (int t = 0; t < m_tokens; ++t) {
                    acc[t] += bf16_to_f32(__ldg(&x[(size_t)t * k + i])) * wf;
                }
            }
            for (int t = 0; t < m_tokens; ++t) {
                float s = warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    if constexpr (OUT_F32) out[(size_t)t * n + row] = s;
                    else out[(size_t)t * n + row] = f32_to_bf16(s);
                }
            }
        }
    }
}

extern "C" __global__ void linear_bf16_batched_mma_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    linear_bf16_batched_mma_impl<false>(x, w, m_tokens, k, n, out);
}

extern "C" __global__ void linear_bf16_batched_mma_f32(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    linear_bf16_batched_mma_impl<true>(x, w, m_tokens, k, n, out);
}

// High-occupancy batched GEMM (M <= 8 per call, 2 rows/warp for M==8, uint4 +
// __bfloat1622float2, zero smem). `row_block` selects the 16-row block; tiled callers
// offset x/out to their 8-token tile.
template <bool OUT_F32, typename OutT>
__device__ __forceinline__ void linear_bf16_batched_warp_impl(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    OutT* __restrict__ out,
    int row_block
) {
    int warp_id = (row_block * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_id * 2;
    if (row0 >= n) return;
    int row1 = row0 + 1;

    if ((k & 7) == 0 && m_tokens >= 4 && m_tokens <= 8 && row1 < n) {
        int k8 = k >> 3;
        const uint4* w8_0 = reinterpret_cast<const uint4*>(w + (size_t)row0 * k);
        const uint4* w8_1 = reinterpret_cast<const uint4*>(w + (size_t)row1 * k);
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int i = lane; i < k8; i += 32) {
            uint4 wv0 = __ldg(&w8_0[i]);
            uint4 wv1 = __ldg(&w8_1[i]);
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
            float2 w0_0 = __bfloat1622float2(wp0[0]);
            float2 w0_1 = __bfloat1622float2(wp0[1]);
            float2 w0_2 = __bfloat1622float2(wp0[2]);
            float2 w0_3 = __bfloat1622float2(wp0[3]);
            float2 w1_0 = __bfloat1622float2(wp1[0]);
            float2 w1_1 = __bfloat1622float2(wp1[1]);
            float2 w1_2 = __bfloat1622float2(wp1[2]);
            float2 w1_3 = __bfloat1622float2(wp1[3]);

            for (int t = 0; t < m_tokens; ++t) {
                const uint4* xt8 = reinterpret_cast<const uint4*>(x + (size_t)t * k);
                uint4 xv = __ldg(&xt8[i]);
                const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp2[0]);
                float2 xf1 = __bfloat1622float2(xp2[1]);
                float2 xf2 = __bfloat1622float2(xp2[2]);
                float2 xf3 = __bfloat1622float2(xp2[3]);
                acc0[t] += xf0.x * w0_0.x + xf0.y * w0_0.y
                         + xf1.x * w0_1.x + xf1.y * w0_1.y
                         + xf2.x * w0_2.x + xf2.y * w0_2.y
                         + xf3.x * w0_3.x + xf3.y * w0_3.y;
                acc1[t] += xf0.x * w1_0.x + xf0.y * w1_0.y
                         + xf1.x * w1_1.x + xf1.y * w1_1.y
                         + xf2.x * w1_2.x + xf2.y * w1_2.y
                         + xf3.x * w1_3.x + xf3.y * w1_3.y;
            }
        }

        for (int t = 0; t < m_tokens; ++t) {
            float s0 = warp_reduce_sum(acc0[t]);
            float s1 = warp_reduce_sum(acc1[t]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    out[(size_t)t * n + row0] = s0;
                    out[(size_t)t * n + row1] = s1;
                } else {
                    out[(size_t)t * n + row0] = f32_to_bf16(s0);
                    out[(size_t)t * n + row1] = f32_to_bf16(s1);
                }
            }
        }
        return;
    }

    int end_row = min(row1 + 1, n);
    for (int row = row0; row < end_row; ++row) {
        const uint16_t* wrow = w + (size_t)row * k;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if ((k & 7) == 0) {
            int k8 = k >> 3;
            const uint4* w8 = reinterpret_cast<const uint4*>(wrow);
            for (int i = lane; i < k8; i += 32) {
                uint4 wv = __ldg(&w8[i]);
                const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 wf0 = __bfloat1622float2(wp2[0]);
                float2 wf1 = __bfloat1622float2(wp2[1]);
                float2 wf2 = __bfloat1622float2(wp2[2]);
                float2 wf3 = __bfloat1622float2(wp2[3]);
                for (int t = 0; t < m_tokens; ++t) {
                    const uint4* xt8 = reinterpret_cast<const uint4*>(x + (size_t)t * k);
                    uint4 xv = __ldg(&xt8[i]);
                    const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf0 = __bfloat1622float2(xp2[0]);
                    float2 xf1 = __bfloat1622float2(xp2[1]);
                    float2 xf2 = __bfloat1622float2(xp2[2]);
                    float2 xf3 = __bfloat1622float2(xp2[3]);
                    acc[t] += xf0.x * wf0.x + xf0.y * wf0.y
                            + xf1.x * wf1.x + xf1.y * wf1.y
                            + xf2.x * wf2.x + xf2.y * wf2.y
                            + xf3.x * wf3.x + xf3.y * wf3.y;
                }
            }
        } else {
            for (int i = lane; i < k; i += 32) {
                float wf = bf16_to_f32(__ldg(&wrow[i]));
                for (int t = 0; t < m_tokens; ++t) {
                    acc[t] += bf16_to_f32(__ldg(&x[(size_t)t * k + i])) * wf;
                }
            }
        }
        for (int t = 0; t < m_tokens; ++t) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                if constexpr (OUT_F32) out[(size_t)t * n + row] = s;
                else out[(size_t)t * n + row] = f32_to_bf16(s);
            }
        }
    }
}

extern "C" __global__ void linear_bf16_batched_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    linear_bf16_batched_warp_impl<false>(x, w, m_tokens, k, n, out, blockIdx.x);
}

// Batched prefill (M > 8): token tiles of 8 on blockIdx.x (fastest-varying, so all tiles
// of one weight row block run back to back and share it through L2), row blocks on
// blockIdx.y. Each output element uses the same per-(row, token) arithmetic as the
// M <= 8 kernel, so prefill matches M <= 8 batches bit for bit.
extern "C" __global__ void linear_bf16_batched_tiled_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    int t0 = blockIdx.x * 8;
    int mt = min(8, m_tokens - t0);
    if (mt <= 0) return;
    linear_bf16_batched_warp_impl<false>(x + (size_t)t0 * k, w, mt, k, n, out + (size_t)t0 * n, blockIdx.y);
}

extern "C" __global__ void linear_bf16_batched_f32(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    linear_bf16_batched_warp_impl<true>(x, w, m_tokens, k, n, out, blockIdx.x);
}

// Batched prefill (M > 8): token tiles of 8 on blockIdx.x (fastest-varying, so all tiles
// of one weight row block run back to back and share it through L2), row blocks on
// blockIdx.y. Each output element uses the same per-(row, token) arithmetic as the
// M <= 8 kernel, so prefill matches M <= 8 batches bit for bit.
extern "C" __global__ void linear_bf16_batched_tiled_f32(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    int m_tokens,
    int k,
    int n,
    float* __restrict__ out
) {
    int t0 = blockIdx.x * 8;
    int mt = min(8, m_tokens - t0);
    if (mt <= 0) return;
    linear_bf16_batched_warp_impl<true>(x + (size_t)t0 * k, w, mt, k, n, out + (size_t)t0 * n, blockIdx.y);
}

extern "C" __global__ void rel_logits_proj_batch_bf16(
    const uint16_t* __restrict__ r,
    const uint16_t* __restrict__ proj,
    int m_tokens,
    int n_heads,
    int d_rel,
    int rel_extent,
    uint16_t* __restrict__ out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int per_tok = n_heads * rel_extent;
    if (idx >= m_tokens * per_tok) return;
    int t = idx / per_tok;
    int rem = idx % per_tok;
    int h = rem / rel_extent;
    int e = rem % rel_extent;
    const uint16_t* rh = r + ((size_t)t * n_heads + h) * d_rel;
    float acc = 0.0f;
    for (int d = 0; d < d_rel; ++d) {
        acc += bf16_to_f32(rh[d]) * bf16_to_f32(proj[d * rel_extent + e]);
    }
    out[idx] = f32_to_bf16(acc);
}

extern "C" __global__ void qk_l2_clip_batch_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ scale,
    int n_heads,
    int head_dim,
    float threshold,
    float eps,
    const int* __restrict__ base_pos_ptr,
    int is_global,
    int n_floor,
    float alpha
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    int base_pos = *base_pos_ptr;
    uint16_t* xh = x + ((size_t)t * n_heads + h) * head_dim;
    const uint16_t* sh = scale ? (scale + h * head_dim) : nullptr;
    float sum_sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float out_scale = 1.0f;
    if (is_global) {
        float ratio = fmaxf((float)(base_pos + t + 1) / (float)n_floor, 1.0f);
        out_scale = 1.0f + alpha * logf(ratio);
    }
    float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrtf(sum_sq)) : 0.0f;
    float clip = fminf(1.0f, threshold / (norm + eps)) * out_scale;
    clip = __shfl_sync(0xFFFFFFFFu, clip, 0);
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]) * clip;
        if (sh) v *= bf16_to_f32(sh[i]);
        xh[i] = f32_to_bf16(v);
    }
}

extern "C" __global__ void kv_cache_write_batch_bf16(
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int kv_dim,
    int kv_cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    int t = blockIdx.y;
    if (t >= m_tokens) return;
    int base_pos = *base_pos_ptr;
    int slot = (base_pos + t) % kv_cap;
    size_t dst = (size_t)slot * kv_dim + i;
    size_t src = (size_t)t * kv_dim + i;
    k_cache[dst] = k[src];
    v_cache[dst] = v[src];
}

extern "C" __global__ void attention_gqa_batch_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int window_size,
    int kv_cap,
    float attn_scale,
    float* __restrict__ out_f32,
    float* __restrict__ lse_f32
) {
    int h = blockIdx.x;
    int t_tok = blockIdx.y;
    int pos = (*base_pos_ptr) + t_tok;
    int lane = threadIdx.x & 31;
    int kv_h = h / (num_q_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;

    const uint16_t* qh = q + ((size_t)t_tok * num_q_heads + h) * head_dim;
    const uint16_t* rbh = rel_bias + ((size_t)t_tok * num_q_heads + h) * rel_extent;

    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? (bf16_to_f32(qh[d]) * attn_scale) : 0.0f;
    }

    int kv_start = (window_size > 0 && pos >= window_size) ? (pos - window_size + 1) : 0;
    float m = -1e30f;
    float l = 0.0f;

    for (int t = kv_start; t <= pos; ++t) {
        int slot = t % kv_cap;
        const uint16_t* kt = k_cache + (size_t)slot * kv_dim + kv_h * head_dim;
        const uint16_t* vt = v_cache + (size_t)slot * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < head_dim) dot += q_reg[j] * bf16_to_f32(kt[d]);
        }
        dot = warp_reduce_sum(dot);
        int dist = pos - t;
        if (lane == 0 && dist >= 0 && dist < rel_extent) {
            dot += bf16_to_f32(rbh[dist]);
        }
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            float vv = (d < head_dim) ? bf16_to_f32(vt[d]) : 0.0f;
            acc[j] = acc[j] * alpha + p * vv;
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out_f32 + ((size_t)t_tok * num_q_heads + h) * head_dim;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = lane + j * 32;
        if (d < head_dim) oh[d] = acc[j] * inv_l;
    }
    if (lane == 0) lse_f32[t_tok * num_q_heads + h] = m + logf(l);
}

extern "C" __global__ void attention_gqa_flash_splitk_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l
) {
    int kv_h = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int G = num_q_heads / num_kv_heads;
    int g = warp_id % G;
    int t_tok = warp_id / G;
    if (t_tok >= m_tokens) return;
    int h = kv_h * G + g;
    int kv_dim = num_kv_heads * 128;

    const uint2* qh2 = reinterpret_cast<const uint2*>(
        q + ((size_t)t_tok * num_q_heads + h) * 128);
    uint2 qv = __ldg(&qh2[lane]);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float2 q0 = __bfloat1622float2(qp[0]);
    float2 q1 = __bfloat1622float2(qp[1]);
    float q_reg[4] = {
        q0.x * attn_scale, q0.y * attn_scale,
        q1.x * attn_scale, q1.y * attn_scale
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint16_t* rbh = rel_bias + ((size_t)t_tok * num_q_heads + h) * rel_extent;
    int base_pos = *base_pos_ptr;

    // Split boundaries are a pure function of each row's own absolute position, never
    // of base_pos or m_tokens. A token's attention output is then bit-identical no matter
    // which verify block (row index, batch size M) computes it, which keeps greedy
    // speculative decoding exact across draft lengths K. Ranges are monotone in the
    // row's position, so the block streams the union [begin(row 0), end(row M-1)).
    int my_pos = base_pos + t_tok;
    int my_kv_start = (window_size > 0 && my_pos >= window_size) ? (my_pos - window_size + 1) : 0;
    int my_chunk = (my_pos + 1 - my_kv_start + num_splits - 1) / num_splits;
    int my_begin = my_kv_start + split * my_chunk;
    int my_end = min(my_pos + 1, my_begin + my_chunk);

    int first_pos = base_pos;
    int first_start = (window_size > 0 && first_pos >= window_size) ? (first_pos - window_size + 1) : 0;
    int first_chunk = (first_pos + 1 - first_start + num_splits - 1) / num_splits;
    int last_pos = base_pos + m_tokens - 1;
    int last_start = (window_size > 0 && last_pos >= window_size) ? (last_pos - window_size + 1) : 0;
    int last_chunk = (last_pos + 1 - last_start + num_splits - 1) / num_splits;
    int t_begin = first_start + split * first_chunk;
    int t_end = min(last_pos + 1, last_start + split * last_chunk + last_chunk);

    float m = -1e30f;
    float l = 0.0f;

    __shared__ uint4 smem_k[16][16];
    __shared__ uint4 smem_v[16][16];

    for (int t_tile = t_begin; t_tile < t_end; t_tile += 16) {
        int tile_len = min(16, t_end - t_tile);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            if (idx < total_vec) {
                int ti = idx >> 4;
                int vi = idx & 15;
                int slot = (t_tile + ti) % kv_cap;
                const uint4* k_ptr = reinterpret_cast<const uint4*>(
                    k_cache + (size_t)slot * kv_dim + kv_h * 128);
                smem_k[ti][vi] = __ldg(&k_ptr[vi]);
            } else {
                int idx2 = idx - total_vec;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int slot = (t_tile + ti) % kv_cap;
                const uint4* v_ptr = reinterpret_cast<const uint4*>(
                    v_cache + (size_t)slot * kv_dim + kv_h * 128);
                smem_v[ti][vi] = __ldg(&v_ptr[vi]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            int t = t_tile + ti;
            if (t >= my_begin && t < my_end) {
                const uint2* sm_k2 = reinterpret_cast<const uint2*>(smem_k[ti]);
                uint2 kv = sm_k2[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 k0 = __bfloat1622float2(kp[0]);
                float2 k1 = __bfloat1622float2(kp[1]);
                float dot = q_reg[0] * k0.x + q_reg[1] * k0.y + q_reg[2] * k1.x + q_reg[3] * k1.y;
                dot = warp_reduce_sum(dot);
                int dist = my_pos - t;
                if (lane == 0 && dist >= 0 && dist < rel_extent) {
                    dot += bf16_to_f32(rbh[dist]);
                }
                float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
                float m_new = fmaxf(m, score);
                float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
                float p = __expf(score - m_new);
                l = l * alpha + p;
                m = m_new;
                const uint2* sm_v2 = reinterpret_cast<const uint2*>(smem_v[ti]);
                uint2 vv = sm_v2[lane];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
                float2 v0 = __bfloat1622float2(vp[0]);
                float2 v1 = __bfloat1622float2(vp[1]);
                acc[0] = acc[0] * alpha + p * v0.x;
                acc[1] = acc[1] * alpha + p * v0.y;
                acc[2] = acc[2] * alpha + p * v1.x;
                acc[3] = acc[3] * alpha + p * v1.y;
            }
        }
        __syncthreads();
    }

    size_t part_idx = ((size_t)t_tok * num_q_heads + h) * num_splits + split;
    float4* po = reinterpret_cast<float4*>(part_out + part_idx * 128);
    po[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
}

// Batched prefill (M > 8): 8-token tiles on blockIdx.z with the same per-row arithmetic.
extern "C" __global__ void attention_gqa_flash_splitk_tiled_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l
) {
    int kv_h = blockIdx.x;
    int split = blockIdx.y;
    // Token tiles of 8 on blockIdx.z (batched prefill). Every row's KV range depends
    // only on its own absolute position, so tiling changes no arithmetic.
    int tile0 = blockIdx.z * 8;
    int tile_m = min(8, m_tokens - tile0);
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int G = num_q_heads / num_kv_heads;
    int g = warp_id % G;
    // Warps past a partial last tile stay alive: the shared-memory KV loads stride by
    // blockDim.x and need every thread. They only skip compute and writes.
    bool active = (warp_id / G) < tile_m;
    int t_tok = tile0 + (active ? warp_id / G : 0);
    int h = kv_h * G + g;
    int kv_dim = num_kv_heads * 128;

    const uint2* qh2 = reinterpret_cast<const uint2*>(
        q + ((size_t)t_tok * num_q_heads + h) * 128);
    uint2 qv = __ldg(&qh2[lane]);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float2 q0 = __bfloat1622float2(qp[0]);
    float2 q1 = __bfloat1622float2(qp[1]);
    float q_reg[4] = {
        q0.x * attn_scale, q0.y * attn_scale,
        q1.x * attn_scale, q1.y * attn_scale
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint16_t* rbh = rel_bias + ((size_t)t_tok * num_q_heads + h) * rel_extent;
    int base_pos = *base_pos_ptr;

    // Split boundaries are a pure function of each row's own absolute position, never
    // of base_pos or m_tokens. A token's attention output is then bit-identical no matter
    // which verify block (row index, batch size M) computes it, which keeps greedy
    // speculative decoding exact across draft lengths K. Ranges are monotone in the
    // row's position, so the block streams the union [begin(row 0), end(row M-1)).
    int my_pos = base_pos + t_tok;
    int my_kv_start = (window_size > 0 && my_pos >= window_size) ? (my_pos - window_size + 1) : 0;
    int my_chunk = (my_pos + 1 - my_kv_start + num_splits - 1) / num_splits;
    int my_begin = my_kv_start + split * my_chunk;
    int my_end = min(my_pos + 1, my_begin + my_chunk);

    int first_pos = base_pos + tile0;
    int first_start = (window_size > 0 && first_pos >= window_size) ? (first_pos - window_size + 1) : 0;
    int first_chunk = (first_pos + 1 - first_start + num_splits - 1) / num_splits;
    int last_pos = base_pos + tile0 + tile_m - 1;
    int last_start = (window_size > 0 && last_pos >= window_size) ? (last_pos - window_size + 1) : 0;
    int last_chunk = (last_pos + 1 - last_start + num_splits - 1) / num_splits;
    int t_begin = first_start + split * first_chunk;
    int t_end = min(last_pos + 1, last_start + split * last_chunk + last_chunk);

    float m = -1e30f;
    float l = 0.0f;

    __shared__ uint4 smem_k[16][16];
    __shared__ uint4 smem_v[16][16];

    for (int t_tile = t_begin; t_tile < t_end; t_tile += 16) {
        int tile_len = min(16, t_end - t_tile);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            if (idx < total_vec) {
                int ti = idx >> 4;
                int vi = idx & 15;
                int slot = (t_tile + ti) % kv_cap;
                const uint4* k_ptr = reinterpret_cast<const uint4*>(
                    k_cache + (size_t)slot * kv_dim + kv_h * 128);
                smem_k[ti][vi] = __ldg(&k_ptr[vi]);
            } else {
                int idx2 = idx - total_vec;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int slot = (t_tile + ti) % kv_cap;
                const uint4* v_ptr = reinterpret_cast<const uint4*>(
                    v_cache + (size_t)slot * kv_dim + kv_h * 128);
                smem_v[ti][vi] = __ldg(&v_ptr[vi]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            int t = t_tile + ti;
            if (active && t >= my_begin && t < my_end) {
                const uint2* sm_k2 = reinterpret_cast<const uint2*>(smem_k[ti]);
                uint2 kv = sm_k2[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 k0 = __bfloat1622float2(kp[0]);
                float2 k1 = __bfloat1622float2(kp[1]);
                float dot = q_reg[0] * k0.x + q_reg[1] * k0.y + q_reg[2] * k1.x + q_reg[3] * k1.y;
                dot = warp_reduce_sum(dot);
                int dist = my_pos - t;
                if (lane == 0 && dist >= 0 && dist < rel_extent) {
                    dot += bf16_to_f32(rbh[dist]);
                }
                float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
                float m_new = fmaxf(m, score);
                float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
                float p = __expf(score - m_new);
                l = l * alpha + p;
                m = m_new;
                const uint2* sm_v2 = reinterpret_cast<const uint2*>(smem_v[ti]);
                uint2 vv = sm_v2[lane];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
                float2 v0 = __bfloat1622float2(vp[0]);
                float2 v1 = __bfloat1622float2(vp[1]);
                acc[0] = acc[0] * alpha + p * v0.x;
                acc[1] = acc[1] * alpha + p * v0.y;
                acc[2] = acc[2] * alpha + p * v1.x;
                acc[3] = acc[3] * alpha + p * v1.y;
            }
        }
        __syncthreads();
    }

    if (!active) return;
    size_t part_idx = ((size_t)t_tok * num_q_heads + h) * num_splits + split;
    float4* po = reinterpret_cast<float4*>(part_out + part_idx * 128);
    po[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
}

extern "C" __global__ void attention_gqa_splitk_reduce_f32(
    const float* __restrict__ part_out,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    int num_q_heads,
    int num_splits,
    float* __restrict__ out_f32,
    float* __restrict__ lse_f32
) {
    int h = blockIdx.x;
    int t_tok = blockIdx.y;
    int lane = threadIdx.x & 31;
    size_t base_idx = ((size_t)t_tok * num_q_heads + h) * num_splits;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (part_l[base_idx + s] > 0.0f) {
            m_global = fmaxf(m_global, part_m[base_idx + s]);
        }
    }

    float l_global = 0.0f;
    float4 sum_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s) {
        float ls = part_l[base_idx + s];
        if (ls > 0.0f) {
            float w = __expf(part_m[base_idx + s] - m_global);
            l_global += ls * w;
            const float4* po = reinterpret_cast<const float4*>(part_out + (base_idx + s) * 128);
            float4 pv = po[lane];
            sum_v.x += pv.x * w;
            sum_v.y += pv.y * w;
            sum_v.z += pv.z * w;
            sum_v.w += pv.w * w;
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float4* oh = reinterpret_cast<float4*>(out_f32 + ((size_t)t_tok * num_q_heads + h) * 128);
    oh[lane] = make_float4(sum_v.x * inv_l, sum_v.y * inv_l, sum_v.z * inv_l, sum_v.w * inv_l);
    if (lane == 0) {
        lse_f32[t_tok * num_q_heads + h] = (l_global > 0.0f) ? (m_global + logf(l_global)) : -1e30f;
    }
}

extern "C" __global__ void gate_sink_batch_bf16(
    const float* __restrict__ attn_out,
    const uint16_t* __restrict__ gate,
    const float* __restrict__ lse,
    const uint16_t* __restrict__ sinks,
    int m_tokens,
    int num_heads,
    int head_dim,
    uint16_t* __restrict__ out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_dim = num_heads * head_dim;
    if (idx >= m_tokens * q_dim) return;
    int t = idx / q_dim;
    int rem = idx % q_dim;
    int h = rem / head_dim;
    float val = attn_out[idx]
              * sigmoidf(bf16_to_f32(gate[idx]))
              * sigmoidf(lse[t * num_heads + h] - bf16_to_f32(sinks[t * num_heads + h]));
    out[idx] = f32_to_bf16(val);
}

extern "C" __global__ void moe_route_topk8_batch_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int num_experts,
    float route_scale,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights
) {
    __shared__ float s_scores[128];
    int t = blockIdx.x;
    int lane = threadIdx.x;
    const float* lg_t = logits + (size_t)t * num_experts;
    int* ids_t = topk_ids + t * 8;
    float* w_t = topk_weights + t * 8;

    for (int e = lane; e < num_experts; e += 32) {
        s_scores[e] = sigmoidf(lg_t[e]) + (bias ? bias[e] : 0.0f);
    }
    __syncwarp();

    for (int k = 0; k < 8; ++k) {
        float best_s = -1e30f;
        int best_e = num_experts;
        for (int e = lane; e < num_experts; e += 32) {
            float sc = s_scores[e];
            if (sc > best_s || (sc == best_s && e < best_e)) {
                best_s = sc;
                best_e = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_down_sync(0xFFFFFFFFu, best_s, off);
            int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, off);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0) {
            ids_t[k] = best_e;
            s_scores[best_e] = -1e30f;
        }
        __syncwarp();
    }

    if (lane < 8) {
        float lg = lg_t[ids_t[lane]];
        float lp = fminf(lg, 0.0f) - log1pf(expf(-fabsf(lg)));
        float max_lp = lp;
        for (int off = 4; off > 0; off >>= 1) {
            max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, off));
        }
        float ex = expf(lp - max_lp);
        float total = ex;
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_xor_sync(0xFFu, total, off);
        }
        w_t[lane] = (ex / total) * route_scale;
    }
}

extern "C" __global__ void moe_nvfp4_w13_swiglu_batch_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_outer_denom,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    __shared__ float sx[2304];
    int t = blockIdx.y >> 3;
    int slot = blockIdx.y & 7;
    const uint16_t* xt = x + (size_t)t * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) sx[i] = bf16_to_f32(xt[i]);
    __syncthreads();

    int flat_slot = t * 8 + slot;
    int e = topk_ids[flat_slot];
    float gamma = topk_weights[flat_slot];

    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= inter) return;

    int k_packed = hidden >> 1;
    int k_blocks = hidden >> 4;
    float global_scale = w13_amax[e] / w13_outer_denom[0];

    size_t row_g = (size_t)e * (2 * inter) + (2 * warp);
    size_t row_u = row_g + 1;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_weight + row_g * k_packed);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_weight + row_u * k_packed);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + row_u * k_blocks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        float scale_g = fp8_e4m3_to_f32(sg[b]) * global_scale;
        float scale_u = fp8_e4m3_to_f32(su[b]) * global_scale;
        uint2 vg = wg2[b];
        uint2 vu = wu2[b];
        const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
        const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);
        int base = b << 4;
        float pg = 0.0f;
        float pu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t bg = wgb[j];
            uint8_t bu = wub[j];
            float x0 = sx[base + 2 * j];
            float x1 = sx[base + 2 * j + 1];
            pg += x0 * e2m1_to_f32(bg & 0xFu) + x1 * e2m1_to_f32(bg >> 4);
            pu += x0 * e2m1_to_f32(bu & 0xFu) + x1 * e2m1_to_f32(bu >> 4);
        }
        acc_g += pg * scale_g;
        acc_u += pu * scale_u;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
            const uint16_t* dgu = delta_gu + (size_t)flat_slot * 2 * inter;
            acc_g += bf16_to_f32(dgu[warp]);
            acc_u += bf16_to_f32(dgu[inter + warp]);
        }
        float sig = sigmoidf(acc_g);
        float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(acc_g / gate_cap)) : acc_g;
        float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(acc_u / up_cap)) : acc_u;
        act_out[(size_t)flat_slot * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gamma);
    }
}

extern "C" __global__ void moe_nvfp4_w2_batch_bf16(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_outer_denom,
    const int* __restrict__ topk_ids,
    int hidden,
    int inter,
    uint16_t* __restrict__ out_bf16
) {
    __shared__ float sx[1152];
    int t = blockIdx.y;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int valid_row = (warp < hidden);

    int k_packed = inter >> 1;
    int k_blocks = inter >> 4;
    float denom = w2_outer_denom[0];
    float total_acc = 0.0f;

    for (int slot = 0; slot < 8; ++slot) {
        int flat_slot = t * 8 + slot;
        const uint16_t* x_slot = act + (size_t)flat_slot * inter;
        for (int i = threadIdx.x; i < inter; i += blockDim.x) sx[i] = bf16_to_f32(x_slot[i]);
        __syncthreads();

        if (valid_row) {
            int e = topk_ids[flat_slot];
            float global_scale = w2_amax[e] / denom;
            size_t row = (size_t)e * hidden + warp;
            const uint2* w2_row = reinterpret_cast<const uint2*>(w2_weight + row * k_packed);
            const uint8_t* s = w2_scale + row * k_blocks;
            float acc = 0.0f;
            for (int b = lane; b < k_blocks; b += 32) {
                float sc = fp8_e4m3_to_f32(s[b]) * global_scale;
                uint2 vw = w2_row[b];
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
                int base = b << 4;
                float p = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = wb[j];
                    p += sx[base + 2 * j] * e2m1_to_f32(byte & 0xFu)
                       + sx[base + 2 * j + 1] * e2m1_to_f32(byte >> 4);
                }
                acc += p * sc;
            }
            total_acc += warp_reduce_sum(acc);
        }
        __syncthreads();
    }

    if (valid_row && lane == 0) out_bf16[(size_t)t * hidden + warp] = f32_to_bf16(total_acc);
}

extern "C" __global__ void moe_mxfp8_w13_swiglu_batch_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    __shared__ float sx[2304];
    int t = blockIdx.y >> 3;
    int slot = blockIdx.y & 7;
    const uint16_t* xt = x + (size_t)t * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) sx[i] = bf16_to_f32(xt[i]);
    __syncthreads();

    int flat_slot = t * 8 + slot;
    int e = topk_ids[flat_slot];
    float gamma = topk_weights[flat_slot];

    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= inter) return;

    int k_blocks = hidden >> 5;
    size_t row_g = (size_t)e * (2 * inter) + (2 * warp);
    size_t row_u = row_g + 1;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * hidden);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + row_u * hidden);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + row_u * k_blocks;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        float scale_g = ue8m0_to_f32(sg[b]);
        float scale_u = ue8m0_to_f32(su[b]);
        float pg = 0.0f;
        float pu = 0.0f;
        for (int half = 0; half < 2; ++half) {
            uint4 vg = wg4[b * 2 + half];
            uint4 vu = wu4[b * 2 + half];
            const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
            const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);
            int base = b * 32 + half * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float xv = sx[base + j];
                pg += xv * fp8_e4m3_to_f32(wgb[j]);
                pu += xv * fp8_e4m3_to_f32(wub[j]);
            }
        }
        acc_g += pg * scale_g;
        acc_u += pu * scale_u;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
            const uint16_t* dgu = delta_gu + (size_t)flat_slot * 2 * inter;
            acc_g += bf16_to_f32(dgu[warp]);
            acc_u += bf16_to_f32(dgu[inter + warp]);
        }
        float sig = sigmoidf(acc_g);
        float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(acc_g / gate_cap)) : acc_g;
        float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(acc_u / up_cap)) : acc_u;
        act_out[(size_t)flat_slot * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gamma);
    }
}

extern "C" __global__ void moe_mxfp8_w2_batch_bf16(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const int* __restrict__ topk_ids,
    int hidden,
    int inter,
    uint16_t* __restrict__ out_bf16
) {
    __shared__ float sx[1152];
    int t = blockIdx.y;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int valid_row = (warp < hidden);

    int k_blocks = inter >> 5;
    float total_acc = 0.0f;

    for (int slot = 0; slot < 8; ++slot) {
        int flat_slot = t * 8 + slot;
        const uint16_t* x_slot = act + (size_t)flat_slot * inter;
        for (int i = threadIdx.x; i < inter; i += blockDim.x) sx[i] = bf16_to_f32(x_slot[i]);
        __syncthreads();

        if (valid_row) {
            int e = topk_ids[flat_slot];
            size_t row = (size_t)e * hidden + warp;
            const uint4* w4 = reinterpret_cast<const uint4*>(w2_weight + row * inter);
            const uint8_t* s = w2_scale + row * k_blocks;
            float acc = 0.0f;
            for (int b = lane; b < k_blocks; b += 32) {
                float sc = ue8m0_to_f32(s[b]);
                float p = 0.0f;
                for (int half = 0; half < 2; ++half) {
                    uint4 vw = w4[b * 2 + half];
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
                    int base = b * 32 + half * 16;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        p += sx[base + j] * fp8_e4m3_to_f32(wb[j]);
                    }
                }
                acc += p * sc;
            }
            total_acc += warp_reduce_sum(acc);
        }
        __syncthreads();
    }

    if (valid_row && lane == 0) out_bf16[(size_t)t * hidden + warp] = f32_to_bf16(total_acc);
}

extern "C" __global__ void softcap_mask_batch_f32(
    float* __restrict__ logits,
    int m_tokens,
    int vocab_size,
    int unpadded_vocab_size,
    float softcap
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_tokens * vocab_size;
    if (idx >= total) return;
    int col = (int)(idx % vocab_size);
    if (col >= unpadded_vocab_size) {
        logits[idx] = -INFINITY;
    } else if (softcap > 0.0f) {
        logits[idx] = softcap * tanhf(logits[idx] / softcap);
    }
}

extern "C" __global__ void argmax_rows_f32(
    const float* __restrict__ logits,
    int vocab_size,
    int row_stride,
    int* __restrict__ out_ids
) {
    __shared__ float smax[8];
    __shared__ int sidx[8];

    int row = blockIdx.x;
    const float* r = logits + (size_t)row * row_stride;
    float best_v = -INFINITY;
    int best_i = 0;

    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = r[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smax[warp] = best_v;
        sidx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float wv = (lane < nwarps) ? smax[lane] : -INFINITY;
        int wi = (lane < nwarps) ? sidx[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            int oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) out_ids[row] = wi;
    }
}

extern "C" __global__ void argmax_rows_stage1_f32(
    const float* __restrict__ logits,
    int vocab_size,
    int row_stride,
    float* __restrict__ part_vals,
    int* __restrict__ part_idxs,
    int num_parts
) {
    __shared__ float smax[8];
    __shared__ int sidx[8];

    int part = blockIdx.x;
    int row = blockIdx.y;
    const float* r = logits + (size_t)row * row_stride;
    int stride = gridDim.x * blockDim.x;

    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = part * blockDim.x + threadIdx.x; i < vocab_size; i += stride) {
        float v = r[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smax[warp] = best_v;
        sidx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float wv = (lane < nwarps) ? smax[lane] : -INFINITY;
        int wi = (lane < nwarps) ? sidx[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            int oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            part_vals[row * num_parts + part] = wv;
            part_idxs[row * num_parts + part] = wi;
        }
    }
}

extern "C" __global__ void argmax_rows_stage2_f32(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_idxs,
    int num_parts,
    int* __restrict__ out_ids
) {
    __shared__ float smax[2];
    __shared__ int sidx[2];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    float best_v = (tid < num_parts) ? part_vals[row * num_parts + tid] : -INFINITY;
    int best_i = (tid < num_parts) ? part_idxs[row * num_parts + tid] : 0;

    int lane = tid & 31;
    int warp = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smax[warp] = best_v;
        sidx[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float v0 = smax[0], v1 = smax[1];
        int i0 = sidx[0], i1 = sidx[1];
        out_ids[row] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    }
}

// ============================================================================
// Expert-Grouped NVFP4 MoE for M=1..8 Verification (CUDA-Graph compatible)
// ============================================================================

extern "C" __global__ void zero_f32_vec(float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

extern "C" __global__ void f32_to_bf16_vec(
    const float* __restrict__ src,
    int n,
    uint16_t* __restrict__ dst
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

extern "C" __global__ void moe_group_experts_batch(
    const int* __restrict__ topk_ids,
    int m_tokens,
    int* __restrict__ unique_e,
    int* __restrict__ group_counts,
    int* __restrict__ group_slots,
    int* __restrict__ num_unique,
    int* __restrict__ tok_perm,
    int* __restrict__ unique_counter
) {
    __shared__ int8_t e_to_u[128];
    e_to_u[threadIdx.x] = -1;
    __syncthreads();

    if (threadIdx.x != 0) return;
    int total = m_tokens * 8;
    int u = 0;
    for (int flat = 0; flat < total; ++flat) {
        int e = topk_ids[flat];
        int found = (e >= 0 && e < 128) ? e_to_u[e] : -1;
        if (found < 0) {
            if (e >= 0 && e < 128) e_to_u[e] = (int8_t)u;
            unique_e[u] = e;
            group_counts[u] = 1;
            group_slots[u * 8] = flat;
            ++u;
        } else {
            int c = group_counts[found];
            if (c < 8) {
                group_slots[found * 8 + c] = flat;
                group_counts[found] = c + 1;
            }
        }
    }
    *num_unique = u;
    if (unique_counter) atomicAdd(unique_counter, u);

    // Per-token slot list ordered by group index. The W2 reduction then sums
    // expert contributions in one fixed order, which makes the whole engine
    // bit-reproducible (atomicAdd ordering used to depend on block scheduling).
    int pos[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = 0; g < u; ++g) {
        int cnt = group_counts[g];
        if (cnt > 8) cnt = 8;
        for (int c = 0; c < cnt; ++c) {
            int sl = group_slots[g * 8 + c];
            int t = sl >> 3;
            if (t < 8 && pos[t] < 8) {
                tok_perm[t * 8 + pos[t]] = sl;
                pos[t] += 1;
            }
        }
    }
}

// Batched-prefill expert grouping (M up to 128 tokens, 8 slots each). One thread per
// expert collects that expert's slots in flat (token, k) order and splits them into
// subgroups of <= 8 slots, laid out expert-major so subgroups sharing an expert's
// weights are adjacent in blockIdx.y and hit L2 together. Per-slot arithmetic in the
// grouped kernels is independent of group composition, and moe_w2_reduce_bf16 sums in
// per-token top-k order, so results match M <= 8 batches bit for bit.
extern "C" __global__ void moe_group_experts_prefill(
    const int* __restrict__ topk_ids,
    int m_tokens,
    int n_experts,
    int* __restrict__ unique_e,
    int* __restrict__ group_counts,
    int* __restrict__ group_slots,
    int* __restrict__ num_groups
) {
    __shared__ int cnt[256];
    __shared__ int base[256];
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
        int g = 0;
        for (int i = 0; i < n_experts; ++i) {
            base[i] = g;
            g += (cnt[i] + 7) >> 3;
        }
        *num_groups = g;
    }
    __syncthreads();
    if (e < n_experts && c > 0) {
        int g = base[e];
        int k = 0;
        for (int flat = 0; flat < total; ++flat) {
            if (topk_ids[flat] != e) continue;
            if (k == 8) {
                ++g;
                k = 0;
            }
            if (k == 0) unique_e[g] = e;
            group_slots[g * 8 + k] = flat;
            ++k;
            group_counts[g] = k;
        }
    }
}

// Exchanges two device buffers of n 16-byte chunks (prefix-cache slot switches).
extern "C" __global__ void swap_u4(uint4* __restrict__ a, uint4* __restrict__ b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint4 t = a[i];
        a[i] = b[i];
        b[i] = t;
    }
}

// dst[r * dst_stride + i] = src[r * row_elems + i]
extern "C" __global__ void copy_rows_strided_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int rows,
    int row_elems,
    int dst_stride
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (i < row_elems && r < rows) {
        dst[(size_t)r * dst_stride + i] = src[(size_t)r * row_elems + i];
    }
}

// Staged rows live in shared memory with their 16-byte chunks XOR-swizzled within each
// aligned group of 8 (pos = j ^ ((j >> 3) & 7)). Lanes walk k with a 64-byte stride,
// which unswizzled hits only 2 of the 8 bank quads; swizzled it spreads over all 8.
__device__ __forceinline__ int stage_swz(int j) {
    return j ^ ((j >> 3) & 7);
}

// Chunk j of a slot row: swizzled shared memory (STAGE) or global memory.
template <bool STAGE>
__device__ __forceinline__ uint4 load_xj(const uint4* row, int j) {
    if constexpr (STAGE) return row[stage_swz(j)];
    else return __ldg(&row[j]);
}

// Prefill W13 core for a compile-time slot count: every slot loop has a static bound, so
// acc_g / acc_u stay in registers. Per-slot arithmetic is exactly the decode kernel's.
template <int CNT>
__device__ __forceinline__ void moe_nvfp4_w13_prefill_core(
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_outer_denom,
    const uint4* const* xrow4,
    const int* slots,
    const float* gammas,
    int e,
    int warp,
    int lane,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    int k_packed = hidden >> 1;
    int k_blocks = hidden >> 4;
    float global_scale = w13_amax[e] / w13_outer_denom[0];

    size_t row_g = (size_t)e * (2 * inter) + (2 * warp);
    size_t row_u = row_g + 1;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_weight + row_g * k_packed);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_weight + row_u * k_packed);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + row_u * k_blocks;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if ((k_blocks & 1) == 0) {
        int k_b2 = k_blocks >> 1;
        const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * k_packed);
        const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + row_u * k_packed);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(sg);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(su);

        for (int b2 = lane; b2 < k_b2; b2 += 32) {
            float2 sg_f2 = fp8x2_to_f32x2(__ldg(&sg2[b2]));
            float2 su_f2 = fp8x2_to_f32x2(__ldg(&su2[b2]));
            float sg0 = sg_f2.x * global_scale;
            float sg1 = sg_f2.y * global_scale;
            float su0 = su_f2.x * global_scale;
            float su1 = su_f2.y * global_scale;
            uint4 vg = __ldg(&wg4[b2]);
            uint4 vu = __ldg(&wu4[b2]);
            const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
            const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);

            for (int sub = 0; sub < 2; ++sub) {
                float scale_g = (sub == 0) ? sg0 : sg1;
                float scale_u = (sub == 0) ? su0 : su1;
                int base = ((b2 << 1) + sub) << 4;
                const uint8_t* wgb_s = wgb + sub * 8;
                const uint8_t* wub_s = wub + sub * 8;

                float wg_f[16];
                float wu_f[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 g2 = e2m1x2_to_f32x2(wgb_s[j]);
                    float2 u2 = e2m1x2_to_f32x2(wub_s[j]);
                    wg_f[2 * j]     = g2.x;
                    wg_f[2 * j + 1] = g2.y;
                    wu_f[2 * j]     = u2.x;
                    wu_f[2 * j + 1] = u2.y;
                }

                #pragma unroll

                for (int c = 0; c < CNT; ++c) {
                    uint4 xv0 = load_xj<true>(xrow4[c], base >> 3);
                    uint4 xv1 = load_xj<true>(xrow4[c], (base >> 3) + 1);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float pg = 0.0f, pu = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f0 = __bfloat1622float2(xp0[q]);
                        float2 f1 = __bfloat1622float2(xp1[q]);
                        pg += f0.x * wg_f[2 * q] + f0.y * wg_f[2 * q + 1]
                            + f1.x * wg_f[8 + 2 * q] + f1.y * wg_f[8 + 2 * q + 1];
                        pu += f0.x * wu_f[2 * q] + f0.y * wu_f[2 * q + 1]
                            + f1.x * wu_f[8 + 2 * q] + f1.y * wu_f[8 + 2 * q + 1];
                    }
                    // Match verify: scale each 16-element dot, not each weight.
                    acc_g[c] += pg * scale_g;
                    acc_u[c] += pu * scale_u;
                }
            }
        }
    } else {
        for (int b = lane; b < k_blocks; b += 32) {
            float scale_g = fp8_e4m3_to_f32(__ldg(&sg[b])) * global_scale;
            float scale_u = fp8_e4m3_to_f32(__ldg(&su[b])) * global_scale;
            uint2 vg = __ldg(&wg2[b]);
            uint2 vu = __ldg(&wu2[b]);
            const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
            const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);
            int base = b << 4;

            float wg_f[16];
            float wu_f[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t bg = wgb[j];
                uint8_t bu = wub[j];
                wg_f[2 * j]     = e2m1_to_f32(bg & 0xFu) * scale_g;
                wg_f[2 * j + 1] = e2m1_to_f32(bg >> 4)   * scale_g;
                wu_f[2 * j]     = e2m1_to_f32(bu & 0xFu) * scale_u;
                wu_f[2 * j + 1] = e2m1_to_f32(bu >> 4)   * scale_u;
            }

            #pragma unroll

            for (int c = 0; c < CNT; ++c) {
                uint4 xv0 = load_xj<true>(xrow4[c], base >> 3);
                uint4 xv1 = load_xj<true>(xrow4[c], (base >> 3) + 1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    pg += f0.x * wg_f[2 * q] + f0.y * wg_f[2 * q + 1]
                        + f1.x * wg_f[8 + 2 * q] + f1.y * wg_f[8 + 2 * q + 1];
                    pu += f0.x * wu_f[2 * q] + f0.y * wu_f[2 * q + 1]
                        + f1.x * wu_f[8 + 2 * q] + f1.y * wu_f[8 + 2 * q + 1];
                }
                acc_g[c] += pg;
                acc_u[c] += pu;
            }
        }
    }

    #pragma unroll

    for (int c = 0; c < CNT; ++c) {
        float g = warp_reduce_sum(acc_g[c]);
        float uval = warp_reduce_sum(acc_u[c]);
        if (lane == 0) {
            if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
                const uint16_t* dgu = delta_gu + (size_t)slots[c] * 2 * inter;
                g += bf16_to_f32(dgu[warp]);
                uval += bf16_to_f32(dgu[inter + warp]);
            }
            float sig = sigmoidf(g);
            float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
            float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(uval / up_cap)) : uval;
            act_out[(size_t)slots[c] * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gammas[c]);
        }
    }
}

extern "C" __global__ void moe_nvfp4_w13_grouped_prefill_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_outer_denom,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    int u = blockIdx.y;
    if (u >= *num_unique) return;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;

    int e = unique_e[u];
    int cnt = group_counts[u];
    if (cnt > 8) cnt = 8;

    int slots[8];
    int toks[8];
    float gammas[8];
    for (int c = 0; c < cnt; ++c) {
        int sl = group_slots[u * 8 + c];
        slots[c] = sl;
        toks[c] = sl >> 3;
        gammas[c] = topk_weights[sl];
    }

    // The block's 8 warps (8 output rows) share one copy of the group's input
    // rows in shared memory instead of each re-reading them from L2. Same values, same
    // arithmetic.
    extern __shared__ uint4 stage_x4[];
    const uint4* xrow4[8];
    {
        int row4 = hidden >> 3;
        for (int idx = threadIdx.x; idx < cnt * row4; idx += blockDim.x) {
            int c = idx / row4;
            int jj = idx - c * row4;
            stage_x4[c * row4 + stage_swz(jj)] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)toks[c] * hidden) + jj);
        }
        __syncthreads();
        for (int c = 0; c < cnt; ++c) xrow4[c] = stage_x4 + (size_t)c * row4;
    }
    if (warp >= inter) return;

#define W13_CORE(N) moe_nvfp4_w13_prefill_core<N>(w13_weight, w13_scale, w13_amax, w13_outer_denom, \
        xrow4, slots, gammas, e, warp, lane, hidden, inter, gate_cap, up_cap, act_out, delta_gu)
    switch (cnt) {
        case 1: W13_CORE(1); break;
        case 2: W13_CORE(2); break;
        case 3: W13_CORE(3); break;
        case 4: W13_CORE(4); break;
        case 5: W13_CORE(5); break;
        case 6: W13_CORE(6); break;
        case 7: W13_CORE(7); break;
        default: W13_CORE(8); break;
    }
#undef W13_CORE
}

extern "C" __global__ __launch_bounds__(256, 2) void moe_nvfp4_w13_grouped_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_outer_denom,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    int u = blockIdx.y;
    if (u >= *num_unique) return;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= inter) return;

    int e = unique_e[u];
    int cnt = group_counts[u];
    if (cnt > 8) cnt = 8;

    int k_packed = hidden >> 1;
    int k_blocks = hidden >> 4;
    float global_scale = w13_amax[e] / w13_outer_denom[0];

    size_t row_g = (size_t)e * (2 * inter) + (2 * warp);
    size_t row_u = row_g + 1;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_weight + row_g * k_packed);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_weight + row_u * k_packed);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + row_u * k_blocks;

    if ((k_blocks & 1) == 0 && cnt == 1) {
        int sl0 = group_slots[u * 8];
        int tok0 = sl0 >> 3;
        float gamma0 = topk_weights[sl0];
        int k_b2 = k_blocks >> 1;
        const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * k_packed);
        const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + row_u * k_packed);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(sg);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(su);
        float acc_g0 = 0.0f;
        float acc_u0 = 0.0f;

        for (int b2 = lane; b2 < k_b2; b2 += 32) {
            float2 sg_f2 = fp8x2_to_f32x2(__ldg(&sg2[b2]));
            float2 su_f2 = fp8x2_to_f32x2(__ldg(&su2[b2]));
            float sg0 = sg_f2.x * global_scale;
            float sg1 = sg_f2.y * global_scale;
            float su0 = su_f2.x * global_scale;
            float su1 = su_f2.y * global_scale;
            uint4 vg = __ldg(&wg4[b2]);
            uint4 vu = __ldg(&wu4[b2]);
            const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
            const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float scale_g = (sub == 0) ? sg0 : sg1;
                float scale_u = (sub == 0) ? su0 : su1;
                int base = ((b2 << 1) + sub) << 4;
                const uint8_t* wgb_s = wgb + sub * 8;
                const uint8_t* wub_s = wub + sub * 8;
                const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)tok0 * hidden + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    float2 g0 = e2m1x2_to_f32x2(wgb_s[q]);
                    float2 g1 = e2m1x2_to_f32x2(wgb_s[4 + q]);
                    float2 u0 = e2m1x2_to_f32x2(wub_s[q]);
                    float2 u1 = e2m1x2_to_f32x2(wub_s[4 + q]);
                    pg += f0.x * g0.x + f0.y * g0.y + f1.x * g1.x + f1.y * g1.y;
                    pu += f0.x * u0.x + f0.y * u0.y + f1.x * u1.x + f1.y * u1.y;
                }
                acc_g0 += pg * scale_g;
                acc_u0 += pu * scale_u;
            }
        }
        float g = warp_reduce_sum(acc_g0);
        float uval = warp_reduce_sum(acc_u0);
        if (lane == 0) {
            if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
                const uint16_t* dgu = delta_gu + (size_t)sl0 * 2 * inter;
                g += bf16_to_f32(dgu[warp]);
                uval += bf16_to_f32(dgu[inter + warp]);
            }
            float sig = sigmoidf(g);
            float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
            float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(uval / up_cap)) : uval;
            act_out[(size_t)sl0 * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gamma0);
        }
        return;
    }

    int slots[8];
    int toks[8];
    float gammas[8];
    for (int c = 0; c < cnt; ++c) {
        int sl = group_slots[u * 8 + c];
        slots[c] = sl;
        toks[c] = sl >> 3;
        gammas[c] = topk_weights[sl];
    }

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if ((k_blocks & 1) == 0) {
        int k_b2 = k_blocks >> 1;
        const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * k_packed);
        const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + row_u * k_packed);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(sg);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(su);

        for (int b2 = lane; b2 < k_b2; b2 += 32) {
            float2 sg_f2 = fp8x2_to_f32x2(__ldg(&sg2[b2]));
            float2 su_f2 = fp8x2_to_f32x2(__ldg(&su2[b2]));
            float sg0 = sg_f2.x * global_scale;
            float sg1 = sg_f2.y * global_scale;
            float su0 = su_f2.x * global_scale;
            float su1 = su_f2.y * global_scale;
            uint4 vg = __ldg(&wg4[b2]);
            uint4 vu = __ldg(&wu4[b2]);
            const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
            const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);

            for (int sub = 0; sub < 2; ++sub) {
                float scale_g = (sub == 0) ? sg0 : sg1;
                float scale_u = (sub == 0) ? su0 : su1;
                int base = ((b2 << 1) + sub) << 4;
                const uint8_t* wgb_s = wgb + sub * 8;
                const uint8_t* wub_s = wub + sub * 8;

                float2 wg_p[8];
                float2 wu_p[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    wg_p[j] = e2m1x2_to_f32x2(wgb_s[j]);
                    wu_p[j] = e2m1x2_to_f32x2(wub_s[j]);
                }

                for (int c = 0; c < cnt; ++c) {
                    const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)toks[c] * hidden + base);
                    uint4 xv0 = __ldg(&xb[0]);
                    uint4 xv1 = __ldg(&xb[1]);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float pg = 0.0f, pu = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f0 = __bfloat1622float2(xp0[q]);
                        float2 f1 = __bfloat1622float2(xp1[q]);
                        pg += f0.x * wg_p[q].x + f0.y * wg_p[q].y
                            + f1.x * wg_p[4 + q].x + f1.y * wg_p[4 + q].y;
                        pu += f0.x * wu_p[q].x + f0.y * wu_p[q].y
                            + f1.x * wu_p[4 + q].x + f1.y * wu_p[4 + q].y;
                    }
                    acc_g[c] += pg * scale_g;
                    acc_u[c] += pu * scale_u;
                }
            }
        }
    } else {
        for (int b = lane; b < k_blocks; b += 32) {
            float scale_g = fp8_e4m3_to_f32(__ldg(&sg[b])) * global_scale;
            float scale_u = fp8_e4m3_to_f32(__ldg(&su[b])) * global_scale;
            uint2 vg = __ldg(&wg2[b]);
            uint2 vu = __ldg(&wu2[b]);
            const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&vg);
            const uint8_t* wub = reinterpret_cast<const uint8_t*>(&vu);
            int base = b << 4;

            float wg_f[16];
            float wu_f[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t bg = wgb[j];
                uint8_t bu = wub[j];
                wg_f[2 * j]     = e2m1_to_f32(bg & 0xFu) * scale_g;
                wg_f[2 * j + 1] = e2m1_to_f32(bg >> 4)   * scale_g;
                wu_f[2 * j]     = e2m1_to_f32(bu & 0xFu) * scale_u;
                wu_f[2 * j + 1] = e2m1_to_f32(bu >> 4)   * scale_u;
            }

            for (int c = 0; c < cnt; ++c) {
                const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)toks[c] * hidden + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    pg += f0.x * wg_f[2 * q] + f0.y * wg_f[2 * q + 1]
                        + f1.x * wg_f[8 + 2 * q] + f1.y * wg_f[8 + 2 * q + 1];
                    pu += f0.x * wu_f[2 * q] + f0.y * wu_f[2 * q + 1]
                        + f1.x * wu_f[8 + 2 * q] + f1.y * wu_f[8 + 2 * q + 1];
                }
                acc_g[c] += pg;
                acc_u[c] += pu;
            }
        }
    }

    for (int c = 0; c < cnt; ++c) {
        float g = warp_reduce_sum(acc_g[c]);
        float uval = warp_reduce_sum(acc_u[c]);
        if (lane == 0) {
            if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
                const uint16_t* dgu = delta_gu + (size_t)slots[c] * 2 * inter;
                g += bf16_to_f32(dgu[warp]);
                uval += bf16_to_f32(dgu[inter + warp]);
            }
            float sig = sigmoidf(g);
            float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
            float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(uval / up_cap)) : uval;
            act_out[(size_t)slots[c] * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gammas[c]);
        }
    }
}


template <bool STAGE>
__device__ __forceinline__ void moe_nvfp4_w2_grouped_impl(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_outer_denom,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    int hidden,
    int inter,
    float* __restrict__ part_f32
) {
    int u = blockIdx.y;
    if (u >= *num_unique) return;
    int q_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    int q_lane = threadIdx.x & 7;

    int e = unique_e[u];
    int cnt = group_counts[u];
    if (cnt > 8) cnt = 8;

    int slots[8];
    for (int c = 0; c < cnt; ++c) slots[c] = group_slots[u * 8 + c];

    // STAGE: the block's 16 output rows share one shared-memory copy of the group's
    // activation rows. Same values, same arithmetic.
    extern __shared__ uint4 stage_a4[];
    const uint4* arow4[8];
    if constexpr (STAGE) {
        int row4 = inter >> 3;
        for (int idx = threadIdx.x; idx < cnt * row4; idx += blockDim.x) {
            int c = idx / row4;
            int jj = idx - c * row4;
            stage_a4[c * row4 + stage_swz(jj)] = __ldg(reinterpret_cast<const uint4*>(act + (size_t)slots[c] * inter) + jj);
        }
        __syncthreads();
        for (int c = 0; c < cnt; ++c) arow4[c] = stage_a4 + (size_t)c * row4;
    } else {
        for (int c = 0; c < cnt; ++c) arow4[c] = reinterpret_cast<const uint4*>(act + (size_t)slots[c] * inter);
    }
    if (q_id >= hidden) return;

    int k_packed = inter >> 1;
    int k_blocks = inter >> 4;
    float global_scale = w2_amax[e] / w2_outer_denom[0];

    size_t row = (size_t)e * hidden + q_id;
    const uint2* w2_row = reinterpret_cast<const uint2*>(w2_weight + row * k_packed);
    const uint8_t* s = w2_scale + row * k_blocks;

    if ((k_blocks & 1) == 0) {
        int k_b2 = k_blocks >> 1;
        const uint4* w2_row4 = reinterpret_cast<const uint4*>(w2_weight + row * k_packed);
        const uint16_t* s2 = reinterpret_cast<const uint16_t*>(s);
        if (cnt == 1) {
            int sl0 = slots[0];
            float acc0 = 0.0f;
            for (int b2 = q_lane; b2 < k_b2; b2 += 8) {
                float2 sc_f2 = fp8x2_to_f32x2(__ldg(&s2[b2]));
                float sc0 = sc_f2.x * global_scale;
                float sc1 = sc_f2.y * global_scale;
                uint4 vw = __ldg(&w2_row4[b2]);
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    float sc = (sub == 0) ? sc0 : sc1;
                    int base = ((b2 << 1) + sub) << 4;
                    const uint8_t* wb_s = wb + sub * 8;
                    uint4 xv0 = load_xj<STAGE>(arow4[0], base >> 3);
                    uint4 xv1 = load_xj<STAGE>(arow4[0], (base >> 3) + 1);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    // Match verify and the multi-slot path: scale after the dot.
                    float wf[16];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 f2 = e2m1x2_to_f32x2(wb_s[j]);
                        wf[2 * j]     = f2.x;
                        wf[2 * j + 1] = f2.y;
                    }
                    float p = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f0 = __bfloat1622float2(xp0[q]);
                        float2 f1 = __bfloat1622float2(xp1[q]);
                        p += f0.x * wf[2 * q] + f0.y * wf[2 * q + 1]
                           + f1.x * wf[8 + 2 * q] + f1.y * wf[8 + 2 * q + 1];
                    }
                    acc0 += p * sc;
                }
            }
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1);
            if (q_lane == 0) part_f32[(size_t)sl0 * hidden + q_id] = acc0;
            return;
        }

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b2 = q_lane; b2 < k_b2; b2 += 8) {
            float2 sc_f2 = fp8x2_to_f32x2(__ldg(&s2[b2]));
            float sc0 = sc_f2.x * global_scale;
            float sc1 = sc_f2.y * global_scale;
            uint4 vw = __ldg(&w2_row4[b2]);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
            for (int sub = 0; sub < 2; ++sub) {
                float sc = (sub == 0) ? sc0 : sc1;
                int base = ((b2 << 1) + sub) << 4;
                const uint8_t* wb_s = wb + sub * 8;

                float wf[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 f2 = e2m1x2_to_f32x2(wb_s[j]);
                    wf[2 * j]     = f2.x;
                    wf[2 * j + 1] = f2.y;
                }

                for (int c = 0; c < cnt; ++c) {
                    uint4 xv0 = load_xj<STAGE>(arow4[c], base >> 3);
                    uint4 xv1 = load_xj<STAGE>(arow4[c], (base >> 3) + 1);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float p = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f0 = __bfloat1622float2(xp0[q]);
                        float2 f1 = __bfloat1622float2(xp1[q]);
                        p += f0.x * wf[2 * q] + f0.y * wf[2 * q + 1]
                           + f1.x * wf[8 + 2 * q] + f1.y * wf[8 + 2 * q + 1];
                    }
                    acc[c] += p * sc;
                }
            }
        }
        for (int c = 0; c < cnt; ++c) {
            float sum = acc[c];
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
            if (q_lane == 0) part_f32[(size_t)slots[c] * hidden + q_id] = sum;
        }
    } else {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b = q_lane; b < k_blocks; b += 8) {
            float sc = fp8_e4m3_to_f32(__ldg(&s[b])) * global_scale;
            uint2 vw = __ldg(&w2_row[b]);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
            int base = b << 4;

            float wf[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t byte = wb[j];
                wf[2 * j]     = e2m1_to_f32(byte & 0xFu) * sc;
                wf[2 * j + 1] = e2m1_to_f32(byte >> 4)   * sc;
            }

            for (int c = 0; c < cnt; ++c) {
                uint4 xv0 = load_xj<STAGE>(arow4[c], base >> 3);
                uint4 xv1 = load_xj<STAGE>(arow4[c], (base >> 3) + 1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float p = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    p += f0.x * wf[2 * q] + f0.y * wf[2 * q + 1]
                       + f1.x * wf[8 + 2 * q] + f1.y * wf[8 + 2 * q + 1];
                }
                acc[c] += p;
            }
        }
        for (int c = 0; c < cnt; ++c) {
            float sum = acc[c];
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
            if (q_lane == 0) part_f32[(size_t)slots[c] * hidden + q_id] = sum;
        }
    }
}


extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_w2_grouped_f32(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_outer_denom,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    int hidden,
    int inter,
    float* __restrict__ part_f32
) {
    int u = blockIdx.y;
    if (u >= *num_unique) return;
    int q_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    int q_lane = threadIdx.x & 7;
    if (q_id >= hidden) return;

    int e = unique_e[u];
    int cnt = group_counts[u];
    if (cnt > 8) cnt = 8;

    int slots[8];
    for (int c = 0; c < cnt; ++c) {
        slots[c] = group_slots[u * 8 + c];
    }

    int k_packed = inter >> 1;
    int k_blocks = inter >> 4;
    float global_scale = w2_amax[e] / w2_outer_denom[0];

    size_t row = (size_t)e * hidden + q_id;
    const uint2* w2_row = reinterpret_cast<const uint2*>(w2_weight + row * k_packed);
    const uint8_t* s = w2_scale + row * k_blocks;

    if ((k_blocks & 1) == 0) {
        int k_b2 = k_blocks >> 1;
        const uint4* w2_row4 = reinterpret_cast<const uint4*>(w2_weight + row * k_packed);
        const uint16_t* s2 = reinterpret_cast<const uint16_t*>(s);
        if (cnt == 1) {
            int sl0 = slots[0];
            float acc0 = 0.0f;
            for (int b2 = q_lane; b2 < k_b2; b2 += 8) {
                float2 sc_f2 = fp8x2_to_f32x2(__ldg(&s2[b2]));
                float sc0 = sc_f2.x * global_scale;
                float sc1 = sc_f2.y * global_scale;
                uint4 vw = __ldg(&w2_row4[b2]);
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    float sc = (sub == 0) ? sc0 : sc1;
                    int base = ((b2 << 1) + sub) << 4;
                    const uint8_t* wb_s = wb + sub * 8;
                    const uint4* xb = reinterpret_cast<const uint4*>(act + (size_t)sl0 * inter + base);
                    uint4 xv0 = __ldg(&xb[0]);
                    uint4 xv1 = __ldg(&xb[1]);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    // Must stay arithmetically identical to the cnt > 1 path below
                    // (same sum order): a token's MoE output must not depend on
                    // whether another token in the verify block shares its expert,
                    // or greedy output changes with the draft length K.
                    float p = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f0 = __bfloat1622float2(xp0[q]);
                        float2 f1 = __bfloat1622float2(xp1[q]);
                        float2 w0 = e2m1x2_to_f32x2(wb_s[q]);
                        float2 w1 = e2m1x2_to_f32x2(wb_s[4 + q]);
                        p += f0.x * w0.x + f0.y * w0.y
                           + f1.x * w1.x + f1.y * w1.y;
                    }
                    acc0 += p * sc;
                }
            }
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2);
            acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1);
            if (q_lane == 0) part_f32[(size_t)sl0 * hidden + q_id] = acc0;
            return;
        }

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b2 = q_lane; b2 < k_b2; b2 += 8) {
            float2 sc_f2 = fp8x2_to_f32x2(__ldg(&s2[b2]));
            float sc0 = sc_f2.x * global_scale;
            float sc1 = sc_f2.y * global_scale;
            uint4 vw = __ldg(&w2_row4[b2]);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
            for (int sub = 0; sub < 2; ++sub) {
                float sc = (sub == 0) ? sc0 : sc1;
                int base = ((b2 << 1) + sub) << 4;
                const uint8_t* wb_s = wb + sub * 8;

                float2 wp[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    wp[j] = e2m1x2_to_f32x2(wb_s[j]);
                }

                for (int c = 0; c < cnt; ++c) {
                    const uint4* xb = reinterpret_cast<const uint4*>(act + (size_t)slots[c] * inter + base);
                    uint4 xv0 = __ldg(&xb[0]);
                    uint4 xv1 = __ldg(&xb[1]);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float p = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 f0 = __bfloat1622float2(xp0[q]);
                        float2 f1 = __bfloat1622float2(xp1[q]);
                        p += f0.x * wp[q].x + f0.y * wp[q].y
                           + f1.x * wp[4 + q].x + f1.y * wp[4 + q].y;
                    }
                    acc[c] += p * sc;
                }
            }
        }
        for (int c = 0; c < cnt; ++c) {
            float sum = acc[c];
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
            if (q_lane == 0) part_f32[(size_t)slots[c] * hidden + q_id] = sum;
        }
    } else {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b = q_lane; b < k_blocks; b += 8) {
            float sc = fp8_e4m3_to_f32(__ldg(&s[b])) * global_scale;
            uint2 vw = __ldg(&w2_row[b]);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&vw);
            int base = b << 4;

            float wf[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t byte = wb[j];
                wf[2 * j]     = e2m1_to_f32(byte & 0xFu) * sc;
                wf[2 * j + 1] = e2m1_to_f32(byte >> 4)   * sc;
            }

            for (int c = 0; c < cnt; ++c) {
                const uint4* xb = reinterpret_cast<const uint4*>(act + (size_t)slots[c] * inter + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float p = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    p += f0.x * wf[2 * q] + f0.y * wf[2 * q + 1]
                       + f1.x * wf[8 + 2 * q] + f1.y * wf[8 + 2 * q + 1];
                }
                acc[c] += p;
            }
        }
        for (int c = 0; c < cnt; ++c) {
            float sum = acc[c];
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
            if (q_lane == 0) part_f32[(size_t)slots[c] * hidden + q_id] = sum;
        }
    }
}

// Batched-prefill variant: dynamic shared memory = 8 * inter * 2 bytes.
extern "C" __global__ void moe_nvfp4_w2_grouped_prefill_f32(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_outer_denom,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    int hidden,
    int inter,
    float* __restrict__ part_f32
) {
    moe_nvfp4_w2_grouped_impl<true>(act, w2_weight, w2_scale, w2_amax, w2_outer_denom, unique_e, group_counts, group_slots, num_unique, hidden, inter, part_f32);
}

// Deterministic W2 reduction: sum the 8 expert contributions of each token in
// group-index order (see moe_group_experts_batch) and emit BF16 directly.
extern "C" __global__ void moe_w2_reduce_bf16(
    const float* __restrict__ part_f32,
    const int* __restrict__ tok_perm,
    int m_tokens,
    int hidden,
    uint16_t* __restrict__ out_bf16
) {
    // Sum in the token's own top-k order (slot = t * 8 + k). Group-index order would
    // depend on which earlier tokens of the same verify block first routed to each
    // expert, making a token's output depend on its row offset within the block and
    // therefore on the speculative draft length K. Every slot of every token < m_tokens
    // is written by exactly one expert group, so no permutation is needed.
    (void)tok_perm;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden) return;
    for (int t = 0; t < m_tokens; ++t) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc += part_f32[(size_t)(t * 8 + k) * hidden + row];
        }
        out_bf16[(size_t)t * hidden + row] = f32_to_bf16(acc);
    }
}

extern "C" __global__ void moe_mxfp8_w13_grouped_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    int u = blockIdx.y;
    if (u >= *num_unique) return;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= inter) return;

    int e = unique_e[u];
    int cnt = group_counts[u];
    if (cnt > 8) cnt = 8;

    int slots[8];
    int toks[8];
    float gammas[8];
    for (int c = 0; c < cnt; ++c) {
        int sl = group_slots[u * 8 + c];
        slots[c] = sl;
        toks[c] = sl >> 3;
        gammas[c] = topk_weights[sl];
    }

    int k_blocks = hidden >> 5;
    size_t row_g = (size_t)e * (2 * inter) + (2 * warp);
    size_t row_u = row_g + 1;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * hidden);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + row_u * hidden);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + row_u * k_blocks;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = lane; b < k_blocks; b += 32) {
        float scale_g = ue8m0_to_f32(__ldg(&sg[b]));
        float scale_u = ue8m0_to_f32(__ldg(&su[b]));

        for (int half = 0; half < 2; ++half) {
            uint4 vg = __ldg(&wg4[b * 2 + half]);
            uint4 vu = __ldg(&wu4[b * 2 + half]);
            const uint16_t* wgb16 = reinterpret_cast<const uint16_t*>(&vg);
            const uint16_t* wub16 = reinterpret_cast<const uint16_t*>(&vu);
            int base = b * 32 + half * 16;

            float wg_f[16];
            float wu_f[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 g2 = fp8x2_to_f32x2(wgb16[j]);
                float2 u2 = fp8x2_to_f32x2(wub16[j]);
                wg_f[2 * j]     = g2.x * scale_g;
                wg_f[2 * j + 1] = g2.y * scale_g;
                wu_f[2 * j]     = u2.x * scale_u;
                wu_f[2 * j + 1] = u2.y * scale_u;
            }

            for (int c = 0; c < cnt; ++c) {
                const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)toks[c] * hidden + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    pg += f0.x * wg_f[2 * q] + f0.y * wg_f[2 * q + 1]
                        + f1.x * wg_f[8 + 2 * q] + f1.y * wg_f[8 + 2 * q + 1];
                    pu += f0.x * wu_f[2 * q] + f0.y * wu_f[2 * q + 1]
                        + f1.x * wu_f[8 + 2 * q] + f1.y * wu_f[8 + 2 * q + 1];
                }
                acc_g[c] += pg;
                acc_u[c] += pu;
            }
        }
    }

    for (int c = 0; c < cnt; ++c) {
        float g = warp_reduce_sum(acc_g[c]);
        float uval = warp_reduce_sum(acc_u[c]);
        if (lane == 0) {
            if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
                const uint16_t* dgu = delta_gu + (size_t)slots[c] * 2 * inter;
                g += bf16_to_f32(dgu[warp]);
                uval += bf16_to_f32(dgu[inter + warp]);
            }
            float sig = sigmoidf(g);
            float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
            float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(uval / up_cap)) : uval;
            act_out[(size_t)slots[c] * inter + warp] = f32_to_bf16(g_cap * sig * u_cap * gammas[c]);
        }
    }
}

extern "C" __global__ void moe_mxfp8_w2_grouped_f32(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    int hidden,
    int inter,
    float* __restrict__ part_f32
) {
    int u = blockIdx.y;
    if (u >= *num_unique) return;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= hidden) return;

    int e = unique_e[u];
    int cnt = group_counts[u];
    if (cnt > 8) cnt = 8;

    int slots[8];
    int toks[8];
    for (int c = 0; c < cnt; ++c) {
        int sl = group_slots[u * 8 + c];
        slots[c] = sl;
        toks[c] = sl >> 3;
    }

    int k_blocks = inter >> 5;
    size_t row = (size_t)e * hidden + warp;
    const uint4* w4 = reinterpret_cast<const uint4*>(w2_weight + row * inter);
    const uint8_t* s = w2_scale + row * k_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = lane; b < k_blocks; b += 32) {
        float sc = ue8m0_to_f32(__ldg(&s[b]));
        for (int half = 0; half < 2; ++half) {
            uint4 vw = __ldg(&w4[b * 2 + half]);
            const uint16_t* wb16 = reinterpret_cast<const uint16_t*>(&vw);
            int base = b * 32 + half * 16;

            float wf[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 f2 = fp8x2_to_f32x2(wb16[j]);
                wf[2 * j]     = f2.x * sc;
                wf[2 * j + 1] = f2.y * sc;
            }

            for (int c = 0; c < cnt; ++c) {
                const uint4* xb = reinterpret_cast<const uint4*>(act + (size_t)slots[c] * inter + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float p = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    p += f0.x * wf[2 * q] + f0.y * wf[2 * q + 1]
                       + f1.x * wf[8 + 2 * q] + f1.y * wf[8 + 2 * q + 1];
                }
                acc[c] += p;
            }
        }
    }

    for (int c = 0; c < cnt; ++c) {
        float sum = warp_reduce_sum(acc[c]);
        if (lane == 0) part_f32[(size_t)slots[c] * hidden + warp] = sum;
    }
}

// ============================================================================
// Multi-segment batched GEMM (M = 1..8) with per-warp row ownership.
//
// Every output element is produced with exactly the same arithmetic as
// `linear_bf16_batched_warp_impl`: a lane-strided k walk (i = lane, lane + 32, ...)
// followed by the identical butterfly warp reduction.  Grouping several
// projections that share the same `x` into one launch therefore does not change
// a single bit of the result, but it keeps all 48 SMs busy (tiny N projections
// no longer run alone) and removes launches.
// ============================================================================
#define GEMM_MAX_SEGS 8

struct GemmSegsDesc {
    unsigned long long w[GEMM_MAX_SEGS];
    unsigned long long o[GEMM_MAX_SEGS];
    int n[GEMM_MAX_SEGS];
    int xsel[GEMM_MAX_SEGS];
    int start[GEMM_MAX_SEGS];
    int count;
};

__device__ __forceinline__ const uint16_t* gemm_pick_x(
    const uint16_t* x0,
    const uint16_t* x1,
    const uint16_t* x2,
    int sel
) {
    return (sel == 0) ? x0 : ((sel == 1) ? x1 : x2);
}

template <int MT, int R, int U, bool OUT_F32>
__device__ __forceinline__ void linear_seg_impl(
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2,
    int k,
    const GemmSegsDesc& segs
) {
    constexpr int M = MT;
    // Resolve every segment field with compile-time indices and select with
    // registers. Row counts are capped by each segment's own `n` so the
    // padding between aligned segments is never processed.
    int total = 0;
    int seg_start[GEMM_MAX_SEGS];
    const uint16_t* seg_ws[GEMM_MAX_SEGS];
    void* seg_os[GEMM_MAX_SEGS];
    int seg_n[GEMM_MAX_SEGS];
    const uint16_t* seg_xs[GEMM_MAX_SEGS];
    #pragma unroll
    for (int s = 0; s < GEMM_MAX_SEGS; ++s) {
        bool live = s < segs.count;
        // A segment's true end is start + n (the next segment's *aligned* start
        // also covers the inter-segment padding, and processing those padding
        // rows would read past the segment's weights and write into the next
        // token's output rows).
        seg_start[s] = live ? segs.start[s] : 0;
        seg_ws[s] = reinterpret_cast<const uint16_t*>(segs.w[s]);
        seg_os[s] = reinterpret_cast<void*>(segs.o[s]);
        seg_n[s] = live ? segs.n[s] : 0;
        seg_xs[s] = live ? gemm_pick_x(x0, x1, x2, segs.xsel[s]) : nullptr;
        if (live) {
            total = segs.start[s] + segs.n[s];
        }
    }

    int per_block = R * (blockDim.x >> 5);
    int row_base = blockIdx.x * per_block;
    if (row_base >= total) return;

    int seg = 0;
    const uint16_t* xs = seg_xs[0];
    const uint16_t* ws = seg_ws[0];
    void* os = seg_os[0];
    int n = seg_n[0];
    int segst = seg_start[0];
    #pragma unroll
    for (int s = 1; s < GEMM_MAX_SEGS; ++s) {
        if (s < segs.count && row_base >= seg_start[s]) {
            seg = s;
            xs = seg_xs[s];
            ws = seg_ws[s];
            os = seg_os[s];
            n = seg_n[s];
            segst = seg_start[s];
        }
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    // Cap rows by the segment's own count: never touch inter-segment padding.
    int local0 = row_base - segst + warp * R;
    int cap = n - local0;
    int nrow = (R < cap) ? R : cap;
    if (nrow <= 0) return;

    int k8 = k >> 3;
    const uint4* w8[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        w8[r] = (r < nrow) ? reinterpret_cast<const uint4*>(ws + (size_t)(local0 + r) * k) : nullptr;
    }
    const uint4* x8[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        x8[t] = reinterpret_cast<const uint4*>(xs + (size_t)t * k);
    }

    float acc[R][M];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < M; ++t) acc[r][t] = 0.0f;
    }

    int i = lane;
    for (; i + 32 * (U - 1) < k8; i += 32 * U) {
        uint4 wv[U][R];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                wv[u][r] = (r < nrow) ? __ldg(&w8[r][i + 32 * u]) : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                uint4 xv = __ldg(&x8[t][i + 32 * u]);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r >= nrow) continue;
                    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv[u][r]);
                    float2 w0 = __bfloat1622float2(wp[0]);
                    float2 w1 = __bfloat1622float2(wp[1]);
                    float2 w2 = __bfloat1622float2(wp[2]);
                    float2 w3 = __bfloat1622float2(wp[3]);
                    acc[r][t] += xf0.x * w0.x + xf0.y * w0.y
                               + xf1.x * w1.x + xf1.y * w1.y
                               + xf2.x * w2.x + xf2.y * w2.y
                               + xf3.x * w3.x + xf3.y * w3.y;
                }
            }
        }
    }
    for (; i < k8; i += 32) {
        uint4 wv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = (r < nrow) ? __ldg(&w8[r][i]) : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            uint4 xv = __ldg(&x8[t][i]);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= nrow) continue;
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv[r]);
                float2 w0 = __bfloat1622float2(wp[0]);
                float2 w1 = __bfloat1622float2(wp[1]);
                float2 w2 = __bfloat1622float2(wp[2]);
                float2 w3 = __bfloat1622float2(wp[3]);
                acc[r][t] += xf0.x * w0.x + xf0.y * w0.y
                           + xf1.x * w1.x + xf1.y * w1.y
                           + xf2.x * w2.x + xf2.y * w2.y
                           + xf3.x * w3.x + xf3.y * w3.y;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= nrow) continue;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            float s = warp_reduce_sum(acc[r][t]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(os)[(size_t)t * n + local0 + r] = s;
                } else {
                    reinterpret_cast<uint16_t*>(os)[(size_t)t * n + local0 + r] = f32_to_bf16(s);
                }
            }
        }
    }
}

#define DEFINE_LINEAR_SEG(NAME, MT, R, U, F32)                                        \
    extern "C" __global__ void NAME(                                                  \
        const uint16_t* __restrict__ x0,                                              \
        const uint16_t* __restrict__ x1,                                              \
        const uint16_t* __restrict__ x2,                                              \
        int k,                                                                        \
        GemmSegsDesc segs                                                             \
    ) {                                                                               \
        linear_seg_impl<MT, R, U, F32>(x0, x1, x2, k, segs);                           \
    }

DEFINE_LINEAR_SEG(linear_seg_bf16_m4, 4, 2, 2, false)
DEFINE_LINEAR_SEG(linear_seg_bf16_m5, 5, 2, 2, false)
DEFINE_LINEAR_SEG(linear_seg_bf16_m6, 6, 2, 2, false)
DEFINE_LINEAR_SEG(linear_seg_bf16_m7, 7, 2, 2, false)
DEFINE_LINEAR_SEG(linear_seg_bf16_m8, 8, 2, 2, false)
DEFINE_LINEAR_SEG(linear_seg_f32_m8, 8, 2, 2, true)
DEFINE_LINEAR_SEG(linear_seg_bf16_m8_r4, 8, 4, 2, false)
DEFINE_LINEAR_SEG(linear_seg_bf16_m8_r1u4, 8, 1, 4, false)
DEFINE_LINEAR_SEG(linear_seg_f32_m8_r4, 8, 4, 2, true)
DEFINE_LINEAR_SEG(linear_seg_f32_m8_r1u4, 8, 1, 4, true)

// ============================================================================
// Memory bandwidth calibration (read-only / copy)
// ============================================================================
extern "C" __global__ void bw_read_u4(
    const uint4* __restrict__ src,
    int n4,
    float* __restrict__ sink
) {
    int stride = gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        uint4 v = __ldg(&src[i]);
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    unsigned m = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (m == 0xDEADBEEFu) sink[0] = 1.0f;
}

extern "C" __global__ void bw_read_u4_unroll(
    const uint4* __restrict__ src,
    int n4,
    float* __restrict__ sink
) {
    int stride = gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n4; i += 4 * stride) {
        uint4 a = __ldg(&src[i]);
        uint4 b = __ldg(&src[i + stride]);
        uint4 c = __ldg(&src[i + 2 * stride]);
        uint4 d = __ldg(&src[i + 3 * stride]);
        acc.x ^= a.x ^ b.x ^ c.x ^ d.x;
        acc.y ^= a.y ^ b.y ^ c.y ^ d.y;
        acc.z ^= a.z ^ b.z ^ c.z ^ d.z;
        acc.w ^= a.w ^ b.w ^ c.w ^ d.w;
    }
    for (; i < n4; i += stride) {
        uint4 v = __ldg(&src[i]);
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    unsigned m = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (m == 0xDEADBEEFu) sink[0] = 1.0f;
}


// ============================================================================
// Speculative-verify (M <= 8) grouped MoE kernels, v2.
//
// Bit-identical to the v1 kernels (moe_*_grouped_{bf16,f32}): each output row is still reduced by one
// warp (W13) or one 8-lane subwarp (W2) with the same lane -> k-chunk assignment, the
// same per-lane accumulation order and the same shuffle tree, so a token's result
// never depends on cnt or on which other tokens share its expert (K-invariance).
// Only the schedule changes:
//   * persistent warps walk a flat (group, row) work list sized by *num_unique, so no
//     CTA is launched for an empty group;
//   * software pipeline: while a warp computes row i, the weight / scale words of its
//     next row are already in flight (a whole row fits in registers: one batch);
//   * weight words are streamed (evict-first), leaving L1 to the group's x / act rows
//     that every output row re-reads (with default caching the weight stream evicted
//     them);
//   * cnt == 1 has its own instantiation; larger groups run one guarded loop whose
//     accumulators stay in registers.
// The host uses these for verify batches of >= 3 tokens (smaller batches are already
// at the bandwidth limit with v1) and falls back to v1 for shapes beyond the register
// tiles below.
// ============================================================================
#define DV_W13NV_NB 3   // uint4 per lane per row: hidden <= 32 * 3 * 32 = 3072
#define DV_W2NV_NB 5    // uint4 per lane per row: inter <= 8 * 5 * 32 = 1280
#define DV_W13MX_NB 3   // 32-blocks per lane per row: hidden <= 32 * 3 * 32 = 3072
#define DV_W2MX_NB 5    // 32-blocks per lane per row: inter <= 8 * 5 * 32 = 1280


// Weight-stream loads: each weight word is read exactly once per call, so stream it
// (ld.global.cs: evict-first in L1 and L2). That leaves L1 to the group's x / act rows,
// which every output row re-reads; with default caching the weight stream kept evicting
// them (measured: -6..-17% kernel time vs __ldg, same bits).
__device__ __forceinline__ uint4 dv_ldw4(const uint4* p) { return __ldcs(p); }
__device__ __forceinline__ uint16_t dv_ldw2(const uint16_t* p) { return __ldcs(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ uint8_t dv_ldw1(const uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned char*>(p)); }

// ---------------------------------------------------------------------------
// NVFP4 W13
// ---------------------------------------------------------------------------
struct DvW13NvRow {
    uint4 g[DV_W13NV_NB];
    uint4 u[DV_W13NV_NB];
    uint16_t sg[DV_W13NV_NB];
    uint16_t su[DV_W13NV_NB];
};

__device__ __forceinline__ void dv_w13nv_issue(
    DvW13NvRow& L, const uint8_t* __restrict__ w13_weight, const uint8_t* __restrict__ w13_scale,
    int e, int row, int lane, int hidden, int inter
) {
    int k_packed = hidden >> 1;
    int k_blocks = hidden >> 4;
    int k_b2 = k_blocks >> 1;
    size_t row_g = (size_t)e * (2 * inter) + (2 * row);
    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * k_packed);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + (row_g + 1) * k_packed);
    const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(w13_scale + row_g * k_blocks);
    const uint16_t* su2 = reinterpret_cast<const uint16_t*>(w13_scale + (row_g + 1) * k_blocks);
    #pragma unroll
    for (int j = 0; j < DV_W13NV_NB; ++j) {
        int b2 = lane + 32 * j;
        if (b2 < k_b2) {
            L.g[j] = dv_ldw4(&wg4[b2]);
            L.u[j] = dv_ldw4(&wu4[b2]);
            L.sg[j] = dv_ldw2(&sg2[b2]);
            L.su[j] = dv_ldw2(&su2[b2]);
        }
    }
}

template <int CNT>
__device__ __forceinline__ void dv_w13nv_compute(
    const DvW13NvRow& L, int cnt_dyn,
    const uint16_t* __restrict__ x, float global_scale, const int* __restrict__ gslots,
    const float* __restrict__ topk_weights, int row, int lane, int hidden, int inter,
    float gate_cap, float up_cap, uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    constexpr int CAP = CNT ? CNT : 8;
    const int ncnt = CNT ? CNT : cnt_dyn;
    int k_b2 = hidden >> 5;
    int slots[CAP];
    const uint16_t* xr[CAP];
    float acc_g[CAP];
    float acc_u[CAP];
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
        if (c >= ncnt) break;
        slots[c] = gslots[c];
        xr[c] = x + (size_t)(slots[c] >> 3) * hidden;
    }
    #pragma unroll
    for (int j = 0; j < DV_W13NV_NB; ++j) {
        int b2 = lane + 32 * j;
        if (b2 >= k_b2) break;
        float2 sg_f2 = fp8x2_to_f32x2(L.sg[j]);
        float2 su_f2 = fp8x2_to_f32x2(L.su[j]);
        float sg0 = sg_f2.x * global_scale;
        float sg1 = sg_f2.y * global_scale;
        float su0 = su_f2.x * global_scale;
        float su1 = su_f2.y * global_scale;
        const uint8_t* wgb = reinterpret_cast<const uint8_t*>(&L.g[j]);
        const uint8_t* wub = reinterpret_cast<const uint8_t*>(&L.u[j]);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            float scale_g = (sub == 0) ? sg0 : sg1;
            float scale_u = (sub == 0) ? su0 : su1;
            int base = ((b2 << 1) + sub) << 4;
            const uint8_t* wgb_s = wgb + sub * 8;
            const uint8_t* wub_s = wub + sub * 8;
            float2 wg_p[8];
            float2 wu_p[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                wg_p[q] = e2m1x2_to_f32x2(wgb_s[q]);
                wu_p[q] = e2m1x2_to_f32x2(wub_s[q]);
            }
            #pragma unroll
            for (int c = 0; c < CAP; ++c) {
                if (c >= ncnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(xr[c] + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    pg += f0.x * wg_p[q].x + f0.y * wg_p[q].y
                        + f1.x * wg_p[4 + q].x + f1.y * wg_p[4 + q].y;
                    pu += f0.x * wu_p[q].x + f0.y * wu_p[q].y
                        + f1.x * wu_p[4 + q].x + f1.y * wu_p[4 + q].y;
                }
                acc_g[c] += pg * scale_g;
                acc_u[c] += pu * scale_u;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        if (c >= ncnt) break;
        float g = warp_reduce_sum(acc_g[c]);
        float uval = warp_reduce_sum(acc_u[c]);
        if (lane == 0) {
            if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
                const uint16_t* dgu = delta_gu + (size_t)slots[c] * 2 * inter;
                g += bf16_to_f32(dgu[row]);
                uval += bf16_to_f32(dgu[inter + row]);
            }
            float sig = sigmoidf(g);
            float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
            float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(uval / up_cap)) : uval;
            act_out[(size_t)slots[c] * inter + row] = f32_to_bf16(g_cap * sig * u_cap * topk_weights[slots[c]]);
        }
    }
}

// Persistent: grid = (n_ctas, 1). Requires hidden % 32 == 0 and hidden <= 3072.
extern "C" __global__ __launch_bounds__(256, 1) void moe_nvfp4_w13_grouped_bf16_v2(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_outer_denom,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    int lane = threadIdx.x & 31;
    int wi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int total = *num_unique * inter;
    if (wi >= total) return;
    int u = wi / inter;
    int row = wi - u * inter;
    int e = unique_e[u];
    DvW13NvRow cur;
    dv_w13nv_issue(cur, w13_weight, w13_scale, e, row, lane, hidden, inter);
    for (;;) {
        int nwi = wi + nw;
        bool more = nwi < total;
        int nu = 0, nrow = 0, ne = 0;
        DvW13NvRow nxt;
        if (more) {
            nu = nwi / inter;
            nrow = nwi - nu * inter;
            ne = unique_e[nu];
            dv_w13nv_issue(nxt, w13_weight, w13_scale, ne, nrow, lane, hidden, inter);
        }
        int cnt = group_counts[u];
        if (cnt > 8) cnt = 8;
        float gs = w13_amax[e] / w13_outer_denom[0];
        const int* gsl = group_slots + u * 8;
        if (cnt == 1) {
            dv_w13nv_compute<1>(cur, 1, x, gs, gsl, topk_weights, row, lane, hidden, inter, gate_cap, up_cap, act_out, delta_gu);
        } else {
            dv_w13nv_compute<0>(cur, cnt, x, gs, gsl, topk_weights, row, lane, hidden, inter, gate_cap, up_cap, act_out, delta_gu);
        }
        if (!more) break;
        wi = nwi; u = nu; row = nrow; e = ne; cur = nxt;
    }
}

// ---------------------------------------------------------------------------
// NVFP4 W2: one warp = 4 output rows of one group, one 8-lane subwarp per row.
// ---------------------------------------------------------------------------
struct DvW2NvRow {
    uint4 w[DV_W2NV_NB];
    uint16_t s[DV_W2NV_NB];
};

__device__ __forceinline__ void dv_w2nv_issue(
    DvW2NvRow& L, const uint8_t* __restrict__ w2_weight, const uint8_t* __restrict__ w2_scale,
    int e, int q_id, int q_lane, int hidden, int inter
) {
    int k_packed = inter >> 1;
    int k_blocks = inter >> 4;
    int k_b2 = k_blocks >> 1;
    size_t row = (size_t)e * hidden + q_id;
    const uint4* w2_row4 = reinterpret_cast<const uint4*>(w2_weight + row * k_packed);
    const uint16_t* s2 = reinterpret_cast<const uint16_t*>(w2_scale + row * k_blocks);
    #pragma unroll
    for (int j = 0; j < DV_W2NV_NB; ++j) {
        int b2 = q_lane + 8 * j;
        if (b2 < k_b2) {
            L.w[j] = dv_ldw4(&w2_row4[b2]);
            L.s[j] = dv_ldw2(&s2[b2]);
        }
    }
}

template <int CNT>
__device__ __forceinline__ void dv_w2nv_compute(
    const DvW2NvRow& L, int cnt_dyn,
    const uint16_t* __restrict__ act, float global_scale, const int* __restrict__ gslots,
    int q_id, int q_lane, int hidden, int inter, float* __restrict__ part_f32
) {
    constexpr int CAP = CNT ? CNT : 8;
    const int ncnt = CNT ? CNT : cnt_dyn;
    int k_b2 = inter >> 5;
    int slots[CAP];
    const uint16_t* ar[CAP];
    float acc[CAP];
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        acc[c] = 0.0f;
        if (c >= ncnt) break;
        slots[c] = gslots[c];
        ar[c] = act + (size_t)slots[c] * inter;
    }
    #pragma unroll
    for (int j = 0; j < DV_W2NV_NB; ++j) {
        int b2 = q_lane + 8 * j;
        if (b2 >= k_b2) break;
        float2 sc_f2 = fp8x2_to_f32x2(L.s[j]);
        float sc0 = sc_f2.x * global_scale;
        float sc1 = sc_f2.y * global_scale;
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&L.w[j]);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            float sc = (sub == 0) ? sc0 : sc1;
            int base = ((b2 << 1) + sub) << 4;
            const uint8_t* wb_s = wb + sub * 8;
            float2 wp[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) wp[q] = e2m1x2_to_f32x2(wb_s[q]);
            #pragma unroll
            for (int c = 0; c < CAP; ++c) {
                if (c >= ncnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(ar[c] + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float p = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    p += f0.x * wp[q].x + f0.y * wp[q].y
                       + f1.x * wp[4 + q].x + f1.y * wp[4 + q].y;
                }
                acc[c] += p * sc;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        if (c >= ncnt) break;
        float sum = acc[c];
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
        if (q_lane == 0) part_f32[(size_t)slots[c] * hidden + q_id] = sum;
    }
}

// Persistent. Requires hidden % 4 == 0, inter % 32 == 0 and inter <= 1280.
extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_w2_grouped_f32_v2(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_outer_denom,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    int hidden,
    int inter,
    float* __restrict__ part_f32
) {
    int lane = threadIdx.x & 31;
    int q_lane = lane & 7;
    int wi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int rows4 = hidden >> 2;
    int total = *num_unique * rows4;
    if (wi >= total) return;
    int u = wi / rows4;
    int q_id = ((wi - u * rows4) << 2) + (lane >> 3);
    int e = unique_e[u];
    DvW2NvRow cur;
    dv_w2nv_issue(cur, w2_weight, w2_scale, e, q_id, q_lane, hidden, inter);
    for (;;) {
        int nwi = wi + nw;
        bool more = nwi < total;
        int nu = 0, nq = 0, ne = 0;
        DvW2NvRow nxt;
        if (more) {
            nu = nwi / rows4;
            nq = ((nwi - nu * rows4) << 2) + (lane >> 3);
            ne = unique_e[nu];
            dv_w2nv_issue(nxt, w2_weight, w2_scale, ne, nq, q_lane, hidden, inter);
        }
        int cnt = group_counts[u];
        if (cnt > 8) cnt = 8;
        float gs = w2_amax[e] / w2_outer_denom[0];
        const int* gsl = group_slots + u * 8;
        if (cnt == 1) {
            dv_w2nv_compute<1>(cur, 1, act, gs, gsl, q_id, q_lane, hidden, inter, part_f32);
        } else {
            dv_w2nv_compute<0>(cur, cnt, act, gs, gsl, q_id, q_lane, hidden, inter, part_f32);
        }
        if (!more) break;
        wi = nwi; u = nu; q_id = nq; e = ne; cur = nxt;
    }
}

// ---------------------------------------------------------------------------
// MXFP8 W13: warp per (gate, up) row pair, lane-strided 32-element blocks as in v1.
// Same pre-scaled arithmetic as v1 (w * ue8m0 scale, then the FMA chain).
// ---------------------------------------------------------------------------
struct DvW13MxRow {
    uint4 g[DV_W13MX_NB][2];
    uint4 u[DV_W13MX_NB][2];
    uint8_t sg[DV_W13MX_NB];
    uint8_t su[DV_W13MX_NB];
};

__device__ __forceinline__ void dv_w13mx_issue(
    DvW13MxRow& L, const uint8_t* __restrict__ w13_weight, const uint8_t* __restrict__ w13_scale,
    int e, int row, int lane, int hidden, int inter
) {
    int k_blocks = hidden >> 5;
    size_t row_g = (size_t)e * (2 * inter) + (2 * row);
    const uint4* wg4 = reinterpret_cast<const uint4*>(w13_weight + row_g * hidden);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w13_weight + (row_g + 1) * hidden);
    const uint8_t* sg = w13_scale + row_g * k_blocks;
    const uint8_t* su = w13_scale + (row_g + 1) * k_blocks;
    #pragma unroll
    for (int j = 0; j < DV_W13MX_NB; ++j) {
        int b = lane + 32 * j;
        if (b < k_blocks) {
            L.g[j][0] = dv_ldw4(&wg4[b * 2]);
            L.g[j][1] = dv_ldw4(&wg4[b * 2 + 1]);
            L.u[j][0] = dv_ldw4(&wu4[b * 2]);
            L.u[j][1] = dv_ldw4(&wu4[b * 2 + 1]);
            L.sg[j] = dv_ldw1(&sg[b]);
            L.su[j] = dv_ldw1(&su[b]);
        }
    }
}

template <int CNT>
__device__ __forceinline__ void dv_w13mx_compute(
    const DvW13MxRow& L, int cnt_dyn,
    const uint16_t* __restrict__ x, const int* __restrict__ gslots, const float* __restrict__ topk_weights,
    int row, int lane, int hidden, int inter, float gate_cap, float up_cap, uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    constexpr int CAP = CNT ? CNT : 8;
    const int ncnt = CNT ? CNT : cnt_dyn;
    int k_blocks = hidden >> 5;
    int slots[CAP];
    const uint16_t* xr[CAP];
    float acc_g[CAP];
    float acc_u[CAP];
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
        if (c >= ncnt) break;
        slots[c] = gslots[c];
        xr[c] = x + (size_t)(slots[c] >> 3) * hidden;
    }
    #pragma unroll
    for (int j = 0; j < DV_W13MX_NB; ++j) {
        int b = lane + 32 * j;
        if (b >= k_blocks) break;
        float scale_g = ue8m0_to_f32(L.sg[j]);
        float scale_u = ue8m0_to_f32(L.su[j]);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint16_t* wgb16 = reinterpret_cast<const uint16_t*>(&L.g[j][half]);
            const uint16_t* wub16 = reinterpret_cast<const uint16_t*>(&L.u[j][half]);
            int base = b * 32 + half * 16;
            float2 wg_p[8];
            float2 wu_p[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                wg_p[q] = fp8x2_to_f32x2(wgb16[q]);
                wu_p[q] = fp8x2_to_f32x2(wub16[q]);
                wg_p[q].x *= scale_g; wg_p[q].y *= scale_g;
                wu_p[q].x *= scale_u; wu_p[q].y *= scale_u;
            }
            #pragma unroll
            for (int c = 0; c < CAP; ++c) {
                if (c >= ncnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(xr[c] + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    pg += f0.x * wg_p[q].x + f0.y * wg_p[q].y
                        + f1.x * wg_p[4 + q].x + f1.y * wg_p[4 + q].y;
                    pu += f0.x * wu_p[q].x + f0.y * wu_p[q].y
                        + f1.x * wu_p[4 + q].x + f1.y * wu_p[4 + q].y;
                }
                acc_g[c] += pg;
                acc_u[c] += pu;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        if (c >= ncnt) break;
        float g = warp_reduce_sum(acc_g[c]);
        float uval = warp_reduce_sum(acc_u[c]);
        if (lane == 0) {
            if (delta_gu) {  // routed-expert LoRA pre-activation deltas [slots, 2 inter] (gate | up)
                const uint16_t* dgu = delta_gu + (size_t)slots[c] * 2 * inter;
                g += bf16_to_f32(dgu[row]);
                uval += bf16_to_f32(dgu[inter + row]);
            }
            float sig = sigmoidf(g);
            float g_cap = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
            float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(uval / up_cap)) : uval;
            act_out[(size_t)slots[c] * inter + row] = f32_to_bf16(g_cap * sig * u_cap * topk_weights[slots[c]]);
        }
    }
}

// Persistent. Requires hidden % 32 == 0 and hidden <= 3072.
extern "C" __global__ __launch_bounds__(256, 1) void moe_mxfp8_w13_grouped_bf16_v2(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    const float* __restrict__ topk_weights,
    int hidden,
    int inter,
    float gate_cap,
    float up_cap,
    uint16_t* __restrict__ act_out,
    const uint16_t* __restrict__ delta_gu
) {
    int lane = threadIdx.x & 31;
    int wi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int total = *num_unique * inter;
    if (wi >= total) return;
    int u = wi / inter;
    int row = wi - u * inter;
    int e = unique_e[u];
    DvW13MxRow cur;
    dv_w13mx_issue(cur, w13_weight, w13_scale, e, row, lane, hidden, inter);
    for (;;) {
        int nwi = wi + nw;
        bool more = nwi < total;
        int nu = 0, nrow = 0, ne = 0;
        DvW13MxRow nxt;
        if (more) {
            nu = nwi / inter;
            nrow = nwi - nu * inter;
            ne = unique_e[nu];
            dv_w13mx_issue(nxt, w13_weight, w13_scale, ne, nrow, lane, hidden, inter);
        }
        int cnt = group_counts[u];
        if (cnt > 8) cnt = 8;
        const int* gsl = group_slots + u * 8;
        if (cnt == 1) {
            dv_w13mx_compute<1>(cur, 1, x, gsl, topk_weights, row, lane, hidden, inter, gate_cap, up_cap, act_out, delta_gu);
        } else {
            dv_w13mx_compute<0>(cur, cnt, x, gsl, topk_weights, row, lane, hidden, inter, gate_cap, up_cap, act_out, delta_gu);
        }
        if (!more) break;
        wi = nwi; u = nu; row = nrow; e = ne; cur = nxt;
    }
}

// ---------------------------------------------------------------------------
// MXFP8 W2: 8-lane subwarp per output row (4 rows per warp, 16 per 128-thread CTA).
// Subwarp lane q plays v1 lanes q, q+8, q+16, q+24 (one accumulator each, same per-lane
// block order vl, vl+32), and the v1 shfl_down tree (16, 8, 4, 2, 1) is replayed
// exactly: 16 and 8 in registers, then 4 / 2 / 1 as shuffles.
// ---------------------------------------------------------------------------
struct DvW2MxRow {
    uint4 w[DV_W2MX_NB][2];
    uint8_t s[DV_W2MX_NB];
};

// Block of slot j for subwarp lane q: j < 4 -> q + 8j (v1 lane q+8j, first pass);
// j == 4 -> q + 32 (v1 lane q, second pass). Covers inter <= 1280 (k_blocks <= 40).
__device__ __forceinline__ int dv_w2mx_block(int q_lane, int j) {
    return j < 4 ? q_lane + 8 * j : q_lane + 32;
}

__device__ __forceinline__ void dv_w2mx_issue(
    DvW2MxRow& L, const uint8_t* __restrict__ w2_weight, const uint8_t* __restrict__ w2_scale,
    int e, int q_id, int q_lane, int hidden, int inter
) {
    int k_blocks = inter >> 5;
    size_t row = (size_t)e * hidden + q_id;
    const uint4* w4 = reinterpret_cast<const uint4*>(w2_weight + row * inter);
    const uint8_t* s = w2_scale + row * k_blocks;
    #pragma unroll
    for (int j = 0; j < DV_W2MX_NB; ++j) {
        int b = dv_w2mx_block(q_lane, j);
        if (b < k_blocks) {
            L.w[j][0] = dv_ldw4(&w4[b * 2]);
            L.w[j][1] = dv_ldw4(&w4[b * 2 + 1]);
            L.s[j] = dv_ldw1(&s[b]);
        }
    }
}

template <int CNT>
__device__ __forceinline__ void dv_w2mx_compute(
    const DvW2MxRow& L, int cnt_dyn,
    const uint16_t* __restrict__ act, const int* __restrict__ gslots,
    int q_id, int q_lane, int hidden, int inter, float* __restrict__ part_f32
) {
    constexpr int CAP = CNT ? CNT : 8;
    const int ncnt = CNT ? CNT : cnt_dyn;
    int k_blocks = inter >> 5;
    int slots[CAP];
    const uint16_t* ar[CAP];
    float acc[4][CAP];
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        acc[0][c] = 0.0f; acc[1][c] = 0.0f; acc[2][c] = 0.0f; acc[3][c] = 0.0f;
        if (c >= ncnt) break;
        slots[c] = gslots[c];
        ar[c] = act + (size_t)slots[c] * inter;
    }
    // v1 order per lane vl: block vl, then block vl + 32 -> slots j = 0..3, then j = 4 (r = 0).
    #pragma unroll
    for (int j = 0; j < DV_W2MX_NB; ++j) {
        int b = dv_w2mx_block(q_lane, j);
        if (b >= k_blocks) continue;
        const int r = j < 4 ? j : 0;
        float sc = ue8m0_to_f32(L.s[j]);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint16_t* wb16 = reinterpret_cast<const uint16_t*>(&L.w[j][half]);
            int base = b * 32 + half * 16;
            float wf[16];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                float2 f2 = fp8x2_to_f32x2(wb16[q]);
                wf[2 * q]     = f2.x * sc;
                wf[2 * q + 1] = f2.y * sc;
            }
            #pragma unroll
            for (int c = 0; c < CAP; ++c) {
                if (c >= ncnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(ar[c] + base);
                uint4 xv0 = __ldg(&xb[0]);
                uint4 xv1 = __ldg(&xb[1]);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float p = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 f0 = __bfloat1622float2(xp0[q]);
                    float2 f1 = __bfloat1622float2(xp1[q]);
                    p += f0.x * wf[2 * q] + f0.y * wf[2 * q + 1]
                       + f1.x * wf[8 + 2 * q] + f1.y * wf[8 + 2 * q + 1];
                }
                acc[r][c] += p;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CAP; ++c) {
        if (c >= ncnt) break;
        float sum = (acc[0][c] + acc[2][c]) + (acc[1][c] + acc[3][c]);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
        if (q_lane == 0) part_f32[(size_t)slots[c] * hidden + q_id] = sum;
    }
}

// Persistent. Requires hidden % 4 == 0, inter % 32 == 0 and inter <= 1280.
extern "C" __global__ __launch_bounds__(128, 2) void moe_mxfp8_w2_grouped_f32_v2(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const int* __restrict__ unique_e,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_slots,
    const int* __restrict__ num_unique,
    int hidden,
    int inter,
    float* __restrict__ part_f32
) {
    int lane = threadIdx.x & 31;
    int q_lane = lane & 7;
    int wi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int rows4 = hidden >> 2;
    int total = *num_unique * rows4;
    if (wi >= total) return;
    int u = wi / rows4;
    int q_id = ((wi - u * rows4) << 2) + (lane >> 3);
    int e = unique_e[u];
    DvW2MxRow cur;
    dv_w2mx_issue(cur, w2_weight, w2_scale, e, q_id, q_lane, hidden, inter);
    for (;;) {
        int nwi = wi + nw;
        bool more = nwi < total;
        int nu = 0, nq = 0, ne = 0;
        DvW2MxRow nxt;
        if (more) {
            nu = nwi / rows4;
            nq = ((nwi - nu * rows4) << 2) + (lane >> 3);
            ne = unique_e[nu];
            dv_w2mx_issue(nxt, w2_weight, w2_scale, ne, nq, q_lane, hidden, inter);
        }
        int cnt = group_counts[u];
        if (cnt > 8) cnt = 8;
        const int* gsl = group_slots + u * 8;
        if (cnt == 1) {
            dv_w2mx_compute<1>(cur, 1, act, gsl, q_id, q_lane, hidden, inter, part_f32);
        } else {
            dv_w2mx_compute<0>(cur, cnt, act, gsl, q_id, q_lane, hidden, inter, part_f32);
        }
        if (!more) break;
        wi = nwi; u = nu; q_id = nq; e = ne; cur = nxt;
    }
}


// ============================================================================
// Speculative-verify (M <= 8) Block Attention Residuals, optionally fused with the
// RMSNorm that consumes them. Bit-identical to attn_res_batch_f32 followed by
// rms_norm_f32_to_bf16:
//   * every reduction keeps v1's thread layout (256 threads, element i owned by thread
//     i % 256, ascending i per thread), the same per-thread expressions and the same
//     block_reduce_sum tree (warp shfl_down tree, then warp 0 over the 8 warp sums);
//   * all sources' sum-of-squares share one pass and one barrier (v1: two barriers per
//     source), likewise all dot products of the CTA's query;
//   * grid = (m_tokens, n_queries): each CTA owns one query slot of one token (v1 ran
//     every query of a token in one CTA), so up to 24 CTAs instead of 8;
//   * the fused RMSNorm replays rms_norm_f32_to_bf16's 128-thread layout and reduction
//     tree on the row held in shared memory, so the F32 row is not re-read from DRAM.
// ============================================================================
#define ARN_THREADS 256
#define ARN_SC 4         // sources per register batch
#define ARN_MAX_HIDDEN 3072

struct AttnResNormTargets {
    const uint16_t* w[3];   // RMSNorm gamma per query slot (nullptr: no gamma)
    uint16_t* out[3];       // BF16 output per query slot (nullptr: no norm for this slot)
};

// Global (BF16) sources. With a partial addend the last source's values
// v = bf16(src) + bf16(addend) live in shared memory (same floats) and are handled
// by separate single-source loops, so the hot loops carry no per-source branch.
__device__ __forceinline__ float arn_g(const AttnResSources& sources, int s, int i, size_t tok_off) {
    return bf16_to_f32(sources.ptrs[s][tok_off + i]);
}

extern "C" __global__ __launch_bounds__(ARN_THREADS) void attn_res_norm_batch_f32(
    AttnResSources sources,
    int n_sources,
    const uint16_t* __restrict__ partial_addend,
    const float* __restrict__ queries_scaled,
    int n_queries,
    int m_tokens,
    int hidden,
    int normalize_values,
    float eps,
    float* __restrict__ out,
    AttnResNormTargets nt,
    float norm_eps
) {
    __shared__ float red[16 * 8];
    __shared__ float rstd_s[16];
    __shared__ float prob_s[16];
    __shared__ float rms_red[4];
    // Static, not dynamic: on GB10 a dynamic-smem launch costs ~6 us extra inside a graph.
    __shared__ float row_s[ARN_MAX_HIDDEN];
    __shared__ float add_s[ARN_MAX_HIDDEN];
    const int t = blockIdx.x;
    const int q = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t tok_off = (size_t)t * hidden;
    (void)n_queries;
    const float* last_s = nullptr;
    if (partial_addend != nullptr) {
        const uint16_t* ls = sources.ptrs[n_sources - 1] + tok_off;
        const uint16_t* la = partial_addend + tok_off;
        for (int i = tid; i < hidden; i += ARN_THREADS) {
            float v = bf16_to_f32(ls[i]);
            v += bf16_to_f32(la[i]);
            add_s[i] = v;
        }
        __syncthreads();
        last_s = add_s;
    }
    const int ns_g = (last_s != nullptr) ? n_sources - 1 : n_sources;

    // Pass 1: sum of squares of every source (v1 order per source).
    for (int s0 = 0; s0 < ns_g; s0 += ARN_SC) {
        float part[ARN_SC];
        #pragma unroll
        for (int k = 0; k < ARN_SC; ++k) part[k] = 0.0f;
        for (int i = tid; i < hidden; i += ARN_THREADS) {
            #pragma unroll
            for (int k = 0; k < ARN_SC; ++k) {
                if (s0 + k < ns_g) {
                    float v = arn_g(sources, s0 + k, i, tok_off);
                    part[k] += v * v;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < ARN_SC; ++k) {
            if (s0 + k < ns_g) {
                float w = warp_reduce_sum(part[k]);
                if (lane == 0) red[(s0 + k) * 8 + warp] = w;
            }
        }
    }
    if (last_s != nullptr) {
        float part = 0.0f;
        for (int i = tid; i < hidden; i += ARN_THREADS) {
            float v = last_s[i];
            part += v * v;
        }
        float w = warp_reduce_sum(part);
        if (lane == 0) red[ns_g * 8 + warp] = w;
    }
    __syncthreads();
    for (int s = warp; s < n_sources; s += ARN_THREADS / 32) {
        float total = (lane < ARN_THREADS / 32) ? red[s * 8 + lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) rstd_s[s] = rsqrtf(total / (float)hidden + eps);
    }
    __syncthreads();

    // Pass 2: logits of this CTA's query.
    const float* qptr = queries_scaled + (size_t)q * hidden;
    for (int s0 = 0; s0 < ns_g; s0 += ARN_SC) {
        float part[ARN_SC];
        float rs[ARN_SC];
        #pragma unroll
        for (int k = 0; k < ARN_SC; ++k) {
            part[k] = 0.0f;
            rs[k] = (s0 + k < ns_g) ? rstd_s[s0 + k] : 0.0f;
        }
        for (int i = tid; i < hidden; i += ARN_THREADS) {
            float qv = qptr[i];
            #pragma unroll
            for (int k = 0; k < ARN_SC; ++k) {
                if (s0 + k < ns_g) {
                    float v = arn_g(sources, s0 + k, i, tok_off);
                    part[k] += (v * rs[k]) * qv;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < ARN_SC; ++k) {
            if (s0 + k < ns_g) {
                float w = warp_reduce_sum(part[k]);
                if (lane == 0) red[(s0 + k) * 8 + warp] = w;
            }
        }
    }
    if (last_s != nullptr) {
        float part = 0.0f;
        float rs = rstd_s[ns_g];
        for (int i = tid; i < hidden; i += ARN_THREADS) {
            float v = last_s[i];
            part += (v * rs) * qptr[i];
        }
        float w = warp_reduce_sum(part);
        if (lane == 0) red[ns_g * 8 + warp] = w;
    }
    __syncthreads();
    for (int s = warp; s < n_sources; s += ARN_THREADS / 32) {
        float total = (lane < ARN_THREADS / 32) ? red[s * 8 + lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) prob_s[s] = total;
    }
    __syncthreads();

    // Softmax over sources (v1: thread 0, same loop order).
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_sources; ++s) mx = fmaxf(mx, prob_s[s]);
        float denom = 0.0f;
        for (int s = 0; s < n_sources; ++s) {
            float p = expf(prob_s[s] - mx);
            prob_s[s] = p;
            denom += p;
        }
        float inv = 1.0f / denom;
        for (int s = 0; s < n_sources; ++s) prob_s[s] *= inv;
    }
    __syncthreads();

    // Mix (v1 per-element order: ascending s).
    uint16_t* nout = nt.out[q];
    float* oq = out + ((size_t)q * m_tokens + t) * hidden;
    for (int i = tid; i < hidden; i += ARN_THREADS) {
        float acc = 0.0f;
        for (int s = 0; s < ns_g; ++s) {
            float v = arn_g(sources, s, i, tok_off);
            float prob = prob_s[s];
            if (normalize_values) prob *= rstd_s[s];
            acc += prob * v;
        }
        if (last_s != nullptr) {
            float v = last_s[i];
            float prob = prob_s[ns_g];
            if (normalize_values) prob *= rstd_s[ns_g];
            acc += prob * v;
        }
        oq[i] = acc;
        if (nout != nullptr) row_s[i] = acc;
    }
    if (nout == nullptr) return;
    __syncthreads();

    // Fused rms_norm_f32_to_bf16 (v1: 128 threads per row).
    if (tid < 128) {
        float sum_sq = 0.0f;
        for (int i = tid; i < hidden; i += 128) {
            float v = row_s[i];
            sum_sq += v * v;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) rms_red[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 4) ? rms_red[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) rms_red[0] = total;
    }
    __syncthreads();
    float rstd = rsqrtf(rms_red[0] / (float)hidden + norm_eps);
    const uint16_t* w = nt.w[q];
    uint16_t* ry = nout + tok_off;
    for (int i = tid; i < hidden; i += ARN_THREADS) {
        float v = row_s[i] * rstd;
        if (w != nullptr) v *= bf16_to_f32(w[i]);
        ry[i] = f32_to_bf16(v);
    }
}

// ===========================================================================
// Verify/decode (M <= 8) fused + tree-aware kernels.
//
// `tree` (nullptr = linear chain) points at TREE_META_INTS int32s describing an M <= 8
// node token tree rooted at row 0 (the anchor at base_pos):
//   [ 0.. 8) depth[j]      logical position of row j is base_pos + depth[j]
//   [ 8..16) anc_mask[j]   bit i set iff row i is an ancestor-or-self of row j
//   [16..40) taps[j][3]    short-conv history of row j, oldest first: v >= 0 is the input
//                          row of tree node v, v < 0 is conv-cache row v + 3
//   [40..48) parent[j]     (-1 for row 0; host bookkeeping only)
// A chain is depth[j] = j, anc_mask[j] = (2 << j) - 1, taps[j][k] = j - 3 + k, so every
// kernel below runs the identical per-row arithmetic for chains and trees, and a tree
// row's result equals the M = 1 sequential forward along its root-to-node path.
// ===========================================================================
#define TREE_DEPTH 0
#define TREE_ANC 8
#define TREE_TAPS 16

__device__ __forceinline__ int tree_depth(const int* tree, int t) {
    return tree ? tree[TREE_DEPTH + t] : t;
}

__device__ __forceinline__ int tree_tap(const int* tree, int t, int k) {
    return tree ? tree[TREE_TAPS + t * 3 + k] : (t - 3 + k);
}

struct SconvDesc {
    const uint16_t* x;        // [m, dim] input rows
    const uint16_t* w;        // static: [dim, 4]; dynamic: static_w [4, dim]
    const uint16_t* dyn_w;    // dynamic: [m, n_heads, 4]; nullptr = static conv
    const uint16_t* cache;    // [3, dim] conv state before row 0
    uint16_t* out;            // [m, dim]
    uint16_t* saved;          // [m, 3, dim] conv state after each row
    float scale;
    int pad;
};

struct SconvDescs {
    SconvDesc d[2];
};

__device__ __forceinline__ float sconv_tap(const SconvDesc& s, const int* tree, int t, int k,
                                           int dim, int d) {
    int v = tree_tap(tree, t, k);
    return (v >= 0) ? bf16_to_f32(s.x[(size_t)v * dim + d])
                    : bf16_to_f32(s.cache[(size_t)(v + 3) * dim + d]);
}

// Short convs (k = 4) of up to two same-width tensors in one launch (blockIdx.y picks the
// descriptor). Same per-row arithmetic as sconv_static_batch_bf16 /
// sconv_dynamic_batch_bf16. A chain carries the three history taps in registers; a tree
// gathers each row's taps (ancestor input rows or conv cache), which yields the same
// values, so both match the sequential forward bit for bit.
template <bool TREE, bool DYN>
__device__ __forceinline__ void sconv_rows(const SconvDesc& s, int m_tokens, int dim, int head_dim,
                                           const int* __restrict__ tree, int d) {
    float w0, w1, w2, w3;
    int h = 0, n_heads = 1;
    if (DYN) {
        h = d / head_dim;
        n_heads = dim / head_dim;
        w0 = bf16_to_f32(s.w[0 * dim + d]);
        w1 = bf16_to_f32(s.w[1 * dim + d]);
        w2 = bf16_to_f32(s.w[2 * dim + d]);
        w3 = bf16_to_f32(s.w[3 * dim + d]);
    } else {
        const uint16_t* w = s.w + (size_t)d * 4;
        w0 = bf16_to_f32(w[0]);
        w1 = bf16_to_f32(w[1]);
        w2 = bf16_to_f32(w[2]);
        w3 = bf16_to_f32(w[3]);
    }
    float c0 = bf16_to_f32(s.cache[0 * dim + d]);
    float c1 = bf16_to_f32(s.cache[1 * dim + d]);
    float c2 = bf16_to_f32(s.cache[2 * dim + d]);
    for (int t = 0; t < m_tokens; ++t) {
        if (TREE) {
            c0 = sconv_tap(s, tree, t, 0, dim, d);
            c1 = sconv_tap(s, tree, t, 1, dim, d);
            c2 = sconv_tap(s, tree, t, 2, dim, d);
        }
        float x_cur = bf16_to_f32(s.x[(size_t)t * dim + d]);
        float acc;
        if (DYN) {
            const uint16_t* dw = s.dyn_w + ((size_t)t * n_heads + h) * 4;
            float v0 = w0 + bf16_to_f32(dw[0]);
            float v1 = w1 + bf16_to_f32(dw[1]);
            float v2 = w2 + bf16_to_f32(dw[2]);
            float v3 = w3 + bf16_to_f32(dw[3]);
            acc = v0 * x_cur + v1 * c2 + v2 * c1 + v3 * c0 + x_cur;
        } else {
            acc = w0 * c0 + w1 * c1 + w2 * c2 + w3 * x_cur + x_cur;
        }
        s.out[(size_t)t * dim + d] = f32_to_bf16(acc * s.scale);
        c0 = c1;
        c1 = c2;
        c2 = x_cur;
        uint16_t* sc = s.saved + (size_t)t * 3 * dim;
        sc[0 * dim + d] = f32_to_bf16(c0);
        sc[1 * dim + d] = f32_to_bf16(c1);
        sc[2 * dim + d] = f32_to_bf16(c2);
    }
}

extern "C" __global__ void sconv_tree_bf16(
    SconvDescs descs,
    int m_tokens,
    int dim,
    int head_dim,
    const int* __restrict__ tree
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    // Constant-index selects keep the descriptors in the param space (a dynamic index
    // would copy them to local memory).
    const SconvDesc s = (blockIdx.y == 0) ? descs.d[0] : descs.d[1];
    if (tree) {
        if (s.dyn_w) sconv_rows<true, true>(s, m_tokens, dim, head_dim, tree, d);
        else sconv_rows<true, false>(s, m_tokens, dim, head_dim, tree, d);
    } else {
        if (s.dyn_w) sconv_rows<false, true>(s, m_tokens, dim, head_dim, tree, d);
        else sconv_rows<false, false>(s, m_tokens, dim, head_dim, tree, d);
    }
}

struct ClipDesc {
    uint16_t* x;              // [m, n_heads, head_dim], clipped in place
    const uint16_t* scale;    // [n_heads, head_dim] or nullptr
    int n_heads;
    int head_dim;
    float threshold;
    int is_global;
};

struct ClipDescs {
    ClipDesc d[3];
};

// q / k / r L2 clips of one layer in one launch (blockIdx.z picks the tensor). Same
// per-head arithmetic as qk_l2_clip_batch_bf16, at each row's logical position.
extern "C" __global__ void qk_l2_clip_tree_bf16(
    ClipDescs descs,
    float eps,
    const int* __restrict__ base_pos_ptr,
    int n_floor,
    float alpha,
    const int* __restrict__ tree
) {
    const ClipDesc c = (blockIdx.z == 0) ? descs.d[0] : ((blockIdx.z == 1) ? descs.d[1] : descs.d[2]);
    int h = blockIdx.x;
    if (h >= c.n_heads) return;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    int base_pos = *base_pos_ptr;
    int head_dim = c.head_dim;
    uint16_t* xh = c.x + ((size_t)t * c.n_heads + h) * head_dim;
    const uint16_t* sh = c.scale ? (c.scale + h * head_dim) : nullptr;
    float sum_sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float out_scale = 1.0f;
    if (c.is_global) {
        float ratio = fmaxf((float)(base_pos + tree_depth(tree, t) + 1) / (float)n_floor, 1.0f);
        out_scale = 1.0f + alpha * logf(ratio);
    }
    float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrtf(sum_sq)) : 0.0f;
    float clip = fminf(1.0f, c.threshold / (norm + eps)) * out_scale;
    clip = __shfl_sync(0xFFFFFFFFu, clip, 0);
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]) * clip;
        if (sh) v *= bf16_to_f32(sh[i]);
        xh[i] = f32_to_bf16(v);
    }
}

// attention_gqa_flash_splitk_f32 for M <= 8 with tree visibility. KV row base_pos + i
// holds tree node i; query row j sees history positions < base_pos and the in-block
// rows of its ancestors, each at its logical position, in ascending logical order (a
// node's ancestors have smaller row indices). Split ranges are taken over logical
// positions exactly as in the chain kernel, so results match the sequential forward.
template <bool TREE>
__device__ __forceinline__ void attn_splitk_tree_body(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ tree
) {
    int kv_h = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int G = num_q_heads / num_kv_heads;
    int g = warp_id % G;
    int t_tok = warp_id / G;
    if (t_tok >= m_tokens) return;
    int h = kv_h * G + g;
    int kv_dim = num_kv_heads * 128;

    __shared__ int s_depth[8];
    __shared__ int s_max_depth;
    unsigned my_anc = 0;
    if (TREE) {
        if (threadIdx.x < 8) {
            s_depth[threadIdx.x] = (threadIdx.x < m_tokens) ? tree[TREE_DEPTH + threadIdx.x] : 0;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int md = 0;
            for (int i = 0; i < m_tokens; ++i) md = max(md, s_depth[i]);
            s_max_depth = md;
        }
        __syncthreads();
        my_anc = (unsigned)tree[TREE_ANC + t_tok];
    }

    const uint2* qh2 = reinterpret_cast<const uint2*>(
        q + ((size_t)t_tok * num_q_heads + h) * 128);
    uint2 qv = __ldg(&qh2[lane]);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float2 q0 = __bfloat1622float2(qp[0]);
    float2 q1 = __bfloat1622float2(qp[1]);
    float q_reg[4] = {
        q0.x * attn_scale, q0.y * attn_scale,
        q1.x * attn_scale, q1.y * attn_scale
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint16_t* rbh = rel_bias + ((size_t)t_tok * num_q_heads + h) * rel_extent;
    int base_pos = *base_pos_ptr;

    int my_pos = base_pos + (TREE ? s_depth[t_tok] : t_tok);
    int my_kv_start = (window_size > 0 && my_pos >= window_size) ? (my_pos - window_size + 1) : 0;
    int my_chunk = (my_pos + 1 - my_kv_start + num_splits - 1) / num_splits;
    int my_begin = my_kv_start + split * my_chunk;
    int my_end = min(my_pos + 1, my_begin + my_chunk);

    // Union over the block's rows: logical ranges start no earlier than row 0's (begin is
    // monotone in position); in-block logical positions map to rows >= themselves, so a
    // range reaching base_pos streams every in-block row.
    int first_pos = base_pos;
    int first_start = (window_size > 0 && first_pos >= window_size) ? (first_pos - window_size + 1) : 0;
    int first_chunk = (first_pos + 1 - first_start + num_splits - 1) / num_splits;
    int last_pos = base_pos + (TREE ? s_max_depth : m_tokens - 1);
    int last_start = (window_size > 0 && last_pos >= window_size) ? (last_pos - window_size + 1) : 0;
    int last_chunk = (last_pos + 1 - last_start + num_splits - 1) / num_splits;
    int t_begin = first_start + split * first_chunk;
    int t_end = min(last_pos + 1, last_start + split * last_chunk + last_chunk);
    if (TREE && t_end > base_pos) t_end = base_pos + m_tokens;

    float m = -1e30f;
    float l = 0.0f;

    __shared__ uint4 smem_k[16][16];
    __shared__ uint4 smem_v[16][16];

    for (int t_tile = t_begin; t_tile < t_end; t_tile += 16) {
        int tile_len = min(16, t_end - t_tile);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            if (idx < total_vec) {
                int ti = idx >> 4;
                int vi = idx & 15;
                int slot = (t_tile + ti) % kv_cap;
                const uint4* k_ptr = reinterpret_cast<const uint4*>(
                    k_cache + (size_t)slot * kv_dim + kv_h * 128);
                smem_k[ti][vi] = __ldg(&k_ptr[vi]);
            } else {
                int idx2 = idx - total_vec;
                int ti = idx2 >> 4;
                int vi = idx2 & 15;
                int slot = (t_tile + ti) % kv_cap;
                const uint4* v_ptr = reinterpret_cast<const uint4*>(
                    v_cache + (size_t)slot * kv_dim + kv_h * 128);
                smem_v[ti][vi] = __ldg(&v_ptr[vi]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            int t = t_tile + ti;
            int lt = t;
            bool vis = true;
            if (TREE && t >= base_pos) {
                int i = t - base_pos;
                vis = (my_anc >> i) & 1u;
                lt = base_pos + s_depth[i];
            }
            if (vis && lt >= my_begin && lt < my_end) {
                const uint2* sm_k2 = reinterpret_cast<const uint2*>(smem_k[ti]);
                uint2 kv = sm_k2[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 k0 = __bfloat1622float2(kp[0]);
                float2 k1 = __bfloat1622float2(kp[1]);
                float dot = q_reg[0] * k0.x + q_reg[1] * k0.y + q_reg[2] * k1.x + q_reg[3] * k1.y;
                dot = warp_reduce_sum(dot);
                int dist = my_pos - lt;
                if (lane == 0 && dist >= 0 && dist < rel_extent) {
                    dot += bf16_to_f32(rbh[dist]);
                }
                float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
                float m_new = fmaxf(m, score);
                float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
                float p = __expf(score - m_new);
                l = l * alpha + p;
                m = m_new;
                const uint2* sm_v2 = reinterpret_cast<const uint2*>(smem_v[ti]);
                uint2 vv = sm_v2[lane];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
                float2 v0 = __bfloat1622float2(vp[0]);
                float2 v1 = __bfloat1622float2(vp[1]);
                acc[0] = acc[0] * alpha + p * v0.x;
                acc[1] = acc[1] * alpha + p * v0.y;
                acc[2] = acc[2] * alpha + p * v1.x;
                acc[3] = acc[3] * alpha + p * v1.y;
            }
        }
        __syncthreads();
    }

    size_t part_idx = ((size_t)t_tok * num_q_heads + h) * num_splits + split;
    float4* po = reinterpret_cast<float4*>(part_out + part_idx * 128);
    po[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
}

extern "C" __global__ void attention_gqa_flash_splitk_tree_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ tree
) {
    if (tree) {
        attn_splitk_tree_body<true>(q, k_cache, v_cache, rel_bias, base_pos_ptr, m_tokens, num_q_heads,
            num_kv_heads, rel_extent, window_size, kv_cap, num_splits, attn_scale, part_out, part_m,
            part_l, tree);
    } else {
        attn_splitk_tree_body<false>(q, k_cache, v_cache, rel_bias, base_pos_ptr, m_tokens, num_q_heads,
            num_kv_heads, rel_extent, window_size, kv_cap, num_splits, attn_scale, part_out, part_m,
            part_l, tree);
    }
}

// attention_gqa_splitk_reduce_f32 + gate_sink_batch_bf16 in one launch (head_dim 128):
// the merged attention row is gated and written as BF16 without the f32 round trip.
extern "C" __global__ void attention_splitk_reduce_gate_bf16(
    const float* __restrict__ part_out,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ sinks,
    int num_q_heads,
    int num_splits,
    uint16_t* __restrict__ out
) {
    int h = blockIdx.x;
    int t_tok = blockIdx.y;
    int lane = threadIdx.x & 31;
    size_t base_idx = ((size_t)t_tok * num_q_heads + h) * num_splits;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (part_l[base_idx + s] > 0.0f) {
            m_global = fmaxf(m_global, part_m[base_idx + s]);
        }
    }

    float l_global = 0.0f;
    float4 sum_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s) {
        float ls = part_l[base_idx + s];
        if (ls > 0.0f) {
            float w = __expf(part_m[base_idx + s] - m_global);
            l_global += ls * w;
            const float4* po = reinterpret_cast<const float4*>(part_out + (base_idx + s) * 128);
            float4 pv = po[lane];
            sum_v.x += pv.x * w;
            sum_v.y += pv.y * w;
            sum_v.z += pv.z * w;
            sum_v.w += pv.w * w;
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float lse = (l_global > 0.0f) ? (m_global + logf(l_global)) : -1e30f;
    float sink_gate = sigmoidf(lse - bf16_to_f32(sinks[t_tok * num_q_heads + h]));
    size_t row = ((size_t)t_tok * num_q_heads + h) * 128 + lane * 4;
    float a[4] = {sum_v.x * inv_l, sum_v.y * inv_l, sum_v.z * inv_l, sum_v.w * inv_l};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float val = a[i] * sigmoidf(bf16_to_f32(gate[row + i])) * sink_gate;
        out[row + i] = f32_to_bf16(val);
    }
}

// Accepted-path compaction after tree verification: for every (layer, element) move KV
// rows base_pos + src[d] -> base_pos + d (d ascending, src[d] > d) of each layer's ring.
struct KvPtrs {
    uint16_t* k[64];
    uint16_t* v[64];
    int cap[64];
};

extern "C" __global__ void tree_kv_compact_bf16(
    const KvPtrs* __restrict__ ptrs,
    int base_pos,
    int kv_dim,
    const int* __restrict__ moves,   // [n_moves][2] = (src row, dst row), dst ascending
    int n_moves
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int layer = blockIdx.y;
    if (i >= kv_dim) return;
    uint16_t* kc = ptrs->k[layer];
    uint16_t* vc = ptrs->v[layer];
    int cap = ptrs->cap[layer];
    for (int mv = 0; mv < n_moves; ++mv) {
        int src = (base_pos + moves[2 * mv]) % cap;
        int dst = (base_pos + moves[2 * mv + 1]) % cap;
        kc[(size_t)dst * kv_dim + i] = kc[(size_t)src * kv_dim + i];
        vc[(size_t)dst * kv_dim + i] = vc[(size_t)src * kv_dim + i];
    }
}

// ---------------------------------------------------------------------------------------
// Shared-KV multi-row verify attention, v2 (M = 1..8, chain or tree): bit-identical to
// attention_gqa_flash_splitk_tree_f32 (v1) with about half its instructions per key.
// One CTA per (kv head, split) stages each 32-key K / V tile once (cp.async, double
// buffered) for all M x G (row, q head) warps, as v1 does. Within a warp:
//   * scores are computed lane-per-key: lane j forms v1's 32 per-lane partial dot
//     products for key j (same FMA expression, same q * scale values) and combines them
//     in exactly v1's shfl_down butterfly order in registers, so no shuffles are needed;
//     the relative-position bias is added the same way;
//   * the running max is an exact warp max-scan over the visible keys (fmaxf is exact and
//     order-free), and both exponentials of every step are lane-parallel;
//   * only v1's recurrence (l > 0 gate, l = l a + p, acc = acc a + p v) runs per key, in
//     the same ascending logical order with the same operands.
// ---------------------------------------------------------------------------------------
#define AV2_TILE 32
#define AV2_KROW 272     // padded K row (bytes): conflict-free lane-per-row 16 B reads

__device__ __forceinline__ void av2_cp_async16(void* smem, const void* gmem) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

// v1's per-lane partial of lane i: q_reg (q * scale, dims 4i..4i+3) . k (same dims).
__device__ __forceinline__ float av2_partial(const float4 qr, uint2 kv) {
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
    float2 k0 = __bfloat1622float2(kp[0]);
    float2 k1 = __bfloat1622float2(kp[1]);
    return qr.x * k0.x + qr.y * k0.y + qr.z * k1.x + qr.w * k1.y;
}

// Shared memory of one v2 CTA (declared once in the kernel; both template bodies use it).
#define KV_PAGE_TOKENS 64
#define KV_PAGE_SHIFT 6

struct __align__(16) Av2Smem {
    float4 q[24][32];                         // q * scale per (row, head) warp
    uint8_t k[2][AV2_TILE * AV2_KROW];        // double-buffered padded K tile
    uint2 v[2][AV2_TILE][32];                 // double-buffered V tile
    int depth[8];
    int max_depth;
};

template <bool TREE>
__device__ __forceinline__ void attn_splitk_v2_body(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ tree,
    Av2Smem& sm,
    const int* __restrict__ page_table
) {
    int kv_h = blockIdx.x;
    int split = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int G = num_q_heads / num_kv_heads;
    int g = warp_id % G;
    int t_tok = warp_id / G;
    bool active = t_tok < m_tokens;          // every thread takes part in the tile loads
    if (!active) t_tok = 0;
    int h = kv_h * G + g;
    int kv_dim = num_kv_heads * 128;

    int* s_depth = sm.depth;
    int& s_max_depth = sm.max_depth;
    float4 (*s_q)[32] = sm.q;
    uint8_t (*s_k)[AV2_TILE * AV2_KROW] = sm.k;
    uint2 (*s_v)[AV2_TILE][32] = sm.v;
    unsigned my_anc = 0;
    if (TREE) {
        if (threadIdx.x < 8) {
            s_depth[threadIdx.x] = (threadIdx.x < m_tokens) ? tree[TREE_DEPTH + threadIdx.x] : 0;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int md = 0;
            for (int i = 0; i < m_tokens; ++i) md = max(md, s_depth[i]);
            s_max_depth = md;
        }
        __syncthreads();
        my_anc = (unsigned)tree[TREE_ANC + t_tok];
    }

    {
        const uint2* qh2 = reinterpret_cast<const uint2*>(q + ((size_t)t_tok * num_q_heads + h) * 128);
        uint2 qv = __ldg(&qh2[lane]);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 q0 = __bfloat1622float2(qp[0]);
        float2 q1 = __bfloat1622float2(qp[1]);
        s_q[warp_id][lane] = make_float4(q0.x * attn_scale, q0.y * attn_scale, q1.x * attn_scale, q1.y * attn_scale);
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint16_t* rbh = rel_bias + ((size_t)t_tok * num_q_heads + h) * rel_extent;
    int base_pos = *base_pos_ptr;

    int my_pos = base_pos + (TREE ? s_depth[t_tok] : t_tok);
    int my_kv_start = (window_size > 0 && my_pos >= window_size) ? (my_pos - window_size + 1) : 0;
    int my_chunk = (my_pos + 1 - my_kv_start + num_splits - 1) / num_splits;
    int my_begin = my_kv_start + split * my_chunk;
    int my_end = min(my_pos + 1, my_begin + my_chunk);

    int first_pos = base_pos;
    int first_start = (window_size > 0 && first_pos >= window_size) ? (first_pos - window_size + 1) : 0;
    int first_chunk = (first_pos + 1 - first_start + num_splits - 1) / num_splits;
    int last_pos = base_pos + (TREE ? s_max_depth : m_tokens - 1);
    int last_start = (window_size > 0 && last_pos >= window_size) ? (last_pos - window_size + 1) : 0;
    int last_chunk = (last_pos + 1 - last_start + num_splits - 1) / num_splits;
    int t_begin = first_start + split * first_chunk;
    int t_end = min(last_pos + 1, last_start + split * last_chunk + last_chunk);
    if (TREE && t_end > base_pos) t_end = base_pos + m_tokens;

    float m = -1e30f;
    float l = 0.0f;

    auto issue = [&](int buf, int t_tile) {
        int tile_len = min(AV2_TILE, t_end - t_tile);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_k = idx < total_vec;
            int i2 = is_k ? idx : idx - total_vec;
            int ti = i2 >> 4;
            int vi = i2 & 15;
            int tk = t_tile + ti;
            // Paged: logical row tk lives in page page_table[tk / 64], row tk % 64.
            int slot = page_table ? (page_table[tk >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) + (tk & (KV_PAGE_TOKENS - 1))
                                  : tk % kv_cap;
            const uint4* src = reinterpret_cast<const uint4*>((is_k ? k_cache : v_cache) + (size_t)slot * kv_dim + kv_h * 128) + vi;
            void* dst = is_k ? (void*)(s_k[buf] + ti * AV2_KROW + vi * 16) : (void*)(&s_v[buf][ti][vi * 2]);
            av2_cp_async16(dst, src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int buf = 0;
    if (t_begin < t_end) issue(0, t_begin);
    __syncthreads();                                   // s_q visible
    const float4* qw = s_q[warp_id];
    for (int t_tile = t_begin; t_tile < t_end; t_tile += AV2_TILE) {
        int tile_len = min(AV2_TILE, t_end - t_tile);
        bool more = t_tile + AV2_TILE < t_end;
        if (more) issue(buf ^ 1, t_tile + AV2_TILE);
        if (more) asm volatile("cp.async.wait_group 1;\n" ::);
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        if (active) {
            // Lane j: key t_tile + j.
            int t = t_tile + lane;
            int lt = t;
            bool vis = lane < tile_len;
            if (TREE && t >= base_pos) {
                int i = t - base_pos;
                vis = vis && ((my_anc >> (i & 31)) & 1u);
                lt = base_pos + s_depth[i & 7];
            }
            vis = vis && lt >= my_begin && lt < my_end;
            unsigned vmask = __ballot_sync(0xFFFFFFFFu, vis);
            if (vmask != 0) {
                float score = 0.0f;
                if (vis) {
                    // v1 lane partials p_0..p_31 combined in shfl_down order:
                    // b_i = (p_i + p_{i+16}) + (p_{i+8} + p_{i+24}), then c_i = b_i + b_{i+4},
                    // d_i = c_i + c_{i+2}, dot = d_0 + d_1.
                    const uint8_t* krow = s_k[buf] + lane * AV2_KROW;
                    float b[8];
                    #pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        uint4 k_a = *reinterpret_cast<const uint4*>(krow + 8 * i);          // partials i, i+1
                        uint4 k_b = *reinterpret_cast<const uint4*>(krow + 8 * (i + 8));    // i+8, i+9
                        uint4 k_c = *reinterpret_cast<const uint4*>(krow + 8 * (i + 16));   // i+16, i+17
                        uint4 k_d = *reinterpret_cast<const uint4*>(krow + 8 * (i + 24));   // i+24, i+25
                        float p0 = av2_partial(qw[i], make_uint2(k_a.x, k_a.y));
                        float p1 = av2_partial(qw[i + 1], make_uint2(k_a.z, k_a.w));
                        float p8 = av2_partial(qw[i + 8], make_uint2(k_b.x, k_b.y));
                        float p9 = av2_partial(qw[i + 9], make_uint2(k_b.z, k_b.w));
                        float p16 = av2_partial(qw[i + 16], make_uint2(k_c.x, k_c.y));
                        float p17 = av2_partial(qw[i + 17], make_uint2(k_c.z, k_c.w));
                        float p24 = av2_partial(qw[i + 24], make_uint2(k_d.x, k_d.y));
                        float p25 = av2_partial(qw[i + 25], make_uint2(k_d.z, k_d.w));
                        b[i] = (p0 + p16) + (p8 + p24);
                        b[i + 1] = (p1 + p17) + (p9 + p25);
                    }
                    float c0 = b[0] + b[4], c1 = b[1] + b[5], c2 = b[2] + b[6], c3 = b[3] + b[7];
                    float d0 = c0 + c2, d1 = c1 + c3;
                    score = d0 + d1;
                    int dist = my_pos - lt;
                    if (dist >= 0 && dist < rel_extent) score += bf16_to_f32(rbh[dist]);
                }
                // Running max over visible keys (exact scan), then both exponentials.
                float x = vis ? score : -INFINITY;
                float incl = x;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    float y = __shfl_up_sync(0xFFFFFFFFu, incl, o);
                    if (lane >= o) incl = fmaxf(incl, y);
                }
                float excl = __shfl_up_sync(0xFFFFFFFFu, incl, 1);
                float m_prev = fmaxf(m, lane == 0 ? -INFINITY : excl);
                float m_new = fmaxf(m, incl);
                float ea = __expf(m_prev - m_new);
                float ep = __expf(score - m_new);
                // v1's recurrence over the visible keys in order.
                unsigned rem = vmask;
                while (rem) {
                    int j = __ffs(rem) - 1;
                    rem &= rem - 1;
                    float a_j = __shfl_sync(0xFFFFFFFFu, ea, j);
                    float p = __shfl_sync(0xFFFFFFFFu, ep, j);
                    float alpha = (l > 0.0f) ? a_j : 0.0f;
                    l = l * alpha + p;
                    uint2 vv = s_v[buf][j][lane];
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
                    float2 v0 = __bfloat1622float2(vp[0]);
                    float2 v1 = __bfloat1622float2(vp[1]);
                    acc[0] = acc[0] * alpha + p * v0.x;
                    acc[1] = acc[1] * alpha + p * v0.y;
                    acc[2] = acc[2] * alpha + p * v1.x;
                    acc[3] = acc[3] * alpha + p * v1.y;
                }
                m = __shfl_sync(0xFFFFFFFFu, m_new, 31);
            }
        }
        __syncthreads();
        buf ^= 1;
    }

    if (!active) return;
    size_t part_idx = ((size_t)t_tok * num_q_heads + h) * num_splits + split;
    float4* po = reinterpret_cast<float4*>(part_out + part_idx * 128);
    po[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
}

extern "C" __global__ void __launch_bounds__(768, 1) attention_gqa_flash_splitk_v2_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ tree
) {
    __shared__ Av2Smem sm;
    if (tree) {
        attn_splitk_v2_body<true>(q, k_cache, v_cache, rel_bias, base_pos_ptr, m_tokens, num_q_heads,
            num_kv_heads, rel_extent, window_size, kv_cap, num_splits, attn_scale, part_out, part_m,
            part_l, tree, sm, nullptr);
    } else {
        attn_splitk_v2_body<false>(q, k_cache, v_cache, rel_bias, base_pos_ptr, m_tokens, num_q_heads,
            num_kv_heads, rel_extent, window_size, kv_cap, num_splits, attn_scale, part_out, part_m,
            part_l, tree, sm, nullptr);
    }
}

// =======================================================================================
// Device-resident greedy acceptance for speculative verify (chain or token tree), fused
// with the commit, so one graph launch verifies, accepts and commits a step.
//
// params (int): [0] eos, [1] budget (tokens the step may still emit), [2] m (nodes).
// state (int, ACC_*): n_commit, n_emit, hit_stop, anchor, path[8], emitted[8].
// The walk matches the host loop: from node 0 emit argmax[cur]; stop on eos / budget;
// otherwise descend to the first child (lowest index) whose token equals it, else stop.
// =======================================================================================
#define TREE_PARENT 40
#define ACC_N_COMMIT 0
#define ACC_N_EMIT 1
#define ACC_HIT_STOP 2
#define ACC_ANCHOR 3
#define ACC_PATH 4
#define ACC_EMITTED 12
#define ACC_INTS 20

__device__ __forceinline__ void accept_greedy_walk(
    const int* __restrict__ tok_ids, const int* __restrict__ tree, const int* __restrict__ argmax,
    const int* __restrict__ params, int* __restrict__ state
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int eos = params[0], budget = params[1], m = params[2];
    int n = 1, n_emit = 0, hit = 0, cur = 0;
    int path[8], emitted[8];
    path[0] = 0;
    while (true) {
        int t = argmax[cur];
        emitted[n_emit++] = t;
        if (t == eos || n_emit >= budget) {
            hit = 1;
            break;
        }
        int next = -1;
        bool any = false;
        for (int c = 0; c < m; ++c) {
            int p = tree ? tree[TREE_PARENT + c] : c - 1;
            if (p == cur) {
                any = true;
                if (next < 0 && tok_ids[c] == t) next = c;
            }
        }
        if (!any || next < 0 || n >= 8) break;
        path[n++] = next;
        cur = next;
    }
    state[ACC_N_COMMIT] = n;
    state[ACC_N_EMIT] = n_emit;
    state[ACC_HIT_STOP] = hit;
    state[ACC_ANCHOR] = emitted[n_emit - 1];
    for (int i = 0; i < 8; ++i) {
        state[ACC_PATH + i] = i < n ? path[i] : -1;
        state[ACC_EMITTED + i] = i < n_emit ? emitted[i] : -1;
    }
}

// Grid 1, block 32.
extern "C" __global__ void accept_greedy_tree_i32(
    const int* __restrict__ tok_ids, const int* __restrict__ tree, const int* __restrict__ argmax,
    const int* __restrict__ params, int* __restrict__ state
) {
    accept_greedy_walk(tok_ids, tree, argmax, params, state);
}

extern "C" __global__ void accept_greedy_chain_i32(
    const int* __restrict__ tok_ids, const int* __restrict__ argmax, const int* __restrict__ params,
    int* __restrict__ state
) {
    accept_greedy_walk(tok_ids, nullptr, argmax, params, state);
}

// Every conv state of every layer restored from the save slot of the last accepted node
// in one launch (replaces 4 x layers copy launches). Grid: entries, block 256.
struct ConvCommitEntry {
    const uint4* saved;   // save slot 0; slot s at + s * vecs
    uint4* cache;
    int vecs;             // 16-byte vectors per state
    int pad;
};

__device__ __forceinline__ void restore_conv_slot(ConvCommitEntry e, int slot) {
    const uint4* src = e.saved + (size_t)slot * e.vecs;
    for (int i = threadIdx.x; i < e.vecs; i += blockDim.x) e.cache[i] = src[i];
}

extern "C" __global__ void conv_commit_dev(const ConvCommitEntry* __restrict__ table, const int* __restrict__ state) {
    restore_conv_slot(table[blockIdx.x], state[ACC_PATH + state[ACC_N_COMMIT] - 1]);
}

extern "C" __global__ void conv_commit_slot(const ConvCommitEntry* __restrict__ table, int slot) {
    restore_conv_slot(table[blockIdx.x], slot);
}

// Tree commit compaction driven by the accepted path in `state` (no-op for a straight
// path): KV rows of every layer and taps rows move path[d] -> d in ascending d, exactly
// as tree_kv_compact_bf16 + the taps copies. Grid: (ceil(max(kv_dim, tap_row) / 256),
// n_layers + 1), block 256; the last y slice compacts the taps.
extern "C" __global__ void tree_commit_compact_dev(
    const KvPtrs* __restrict__ ptrs, int n_layers, const int* __restrict__ base_pos_ptr, int kv_dim,
    const int* __restrict__ state, uint16_t* __restrict__ taps, int tap_row
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int layer = blockIdx.y;
    int n = state[ACC_N_COMMIT];
    if (layer == n_layers) {
        if (i >= tap_row) return;
        for (int d = 1; d < n; ++d) {
            int src = state[ACC_PATH + d];
            if (src != d) taps[(size_t)d * tap_row + i] = taps[(size_t)src * tap_row + i];
        }
        return;
    }
    if (i >= kv_dim) return;
    int base_pos = *base_pos_ptr;
    uint16_t* kc = ptrs->k[layer];
    uint16_t* vc = ptrs->v[layer];
    int cap = ptrs->cap[layer];
    for (int d = 1; d < n; ++d) {
        int s = state[ACC_PATH + d];
        if (s == d) continue;
        int src = (base_pos + s) % cap;
        int dst = (base_pos + d) % cap;
        kc[(size_t)dst * kv_dim + i] = kc[(size_t)src * kv_dim + i];
        vc[(size_t)dst * kv_dim + i] = vc[(size_t)src * kv_dim + i];
    }
}

// =======================================================================================
// Paged global KV (64-token pages from a shared pool; a lane's page table maps logical
// page -> pool page). Pool layout per global layer: [pool_pages * 64][kv_dim] for K and V.
// =======================================================================================

// kv_cache_write_batch_bf16 into a paged cache. Grid (ceil(kv_dim / 256), m), block 256.
extern "C" __global__ void kv_cache_write_paged_bf16(
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ k_pool,
    uint16_t* __restrict__ v_pool,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int kv_dim,
    const int* __restrict__ page_table
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    int t = blockIdx.y;
    if (t >= m_tokens) return;
    int p = *base_pos_ptr + t;
    int slot = (page_table[p >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) + (p & (KV_PAGE_TOKENS - 1));
    size_t dst = (size_t)slot * kv_dim + i;
    size_t src = (size_t)t * kv_dim + i;
    k_pool[dst] = k[src];
    v_pool[dst] = v[src];
}

// attention_gqa_flash_splitk_v2_f32 over a paged cache (identical arithmetic; only the
// row addressing differs, so results are bit-identical to a contiguous cache).
extern "C" __global__ void __launch_bounds__(768, 1) attention_gqa_flash_splitk_paged_f32(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_pool,
    const uint16_t* __restrict__ v_pool,
    const uint16_t* __restrict__ rel_bias,
    const int* __restrict__ base_pos_ptr,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int kv_cap,
    int num_splits,
    float attn_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ tree,
    const int* __restrict__ page_table
) {
    __shared__ Av2Smem sm;
    if (tree) {
        attn_splitk_v2_body<true>(q, k_pool, v_pool, rel_bias, base_pos_ptr, m_tokens, num_q_heads,
            num_kv_heads, rel_extent, window_size, kv_cap, num_splits, attn_scale, part_out, part_m,
            part_l, tree, sm, page_table);
    } else {
        attn_splitk_v2_body<false>(q, k_pool, v_pool, rel_bias, base_pos_ptr, m_tokens, num_q_heads,
            num_kv_heads, rel_extent, window_size, kv_cap, num_splits, attn_scale, part_out, part_m,
            part_l, tree, sm, page_table);
    }
}

// Copies logical KV rows p0 .. p0 + n_rows (K and V, kv_dim each) between caches that are
// either rings (row p at p % cap) or paged (page table). Grid n_rows, block 128.
extern "C" __global__ void kv_rows_copy_bf16(
    const uint16_t* __restrict__ src_k, const uint16_t* __restrict__ src_v, int src_cap, const int* __restrict__ src_pt,
    uint16_t* __restrict__ dst_k, uint16_t* __restrict__ dst_v, int dst_cap, const int* __restrict__ dst_pt,
    int p0, int kv_dim
) {
    int p = p0 + blockIdx.x;
    int s = src_pt ? (src_pt[p >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) + (p & (KV_PAGE_TOKENS - 1)) : p % src_cap;
    int d = dst_pt ? (dst_pt[p >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) + (p & (KV_PAGE_TOKENS - 1)) : p % dst_cap;
    const uint4* sk = reinterpret_cast<const uint4*>(src_k + (size_t)s * kv_dim);
    const uint4* sv = reinterpret_cast<const uint4*>(src_v + (size_t)s * kv_dim);
    uint4* dk = reinterpret_cast<uint4*>(dst_k + (size_t)d * kv_dim);
    uint4* dv = reinterpret_cast<uint4*>(dst_v + (size_t)d * kv_dim);
    for (int i = threadIdx.x; i < kv_dim / 8; i += blockDim.x) {
        dk[i] = sk[i];
        dv[i] = sv[i];
    }
}

// conv_commit_dev for several lanes at once: lane l restores its entries
// table[l * per_lane ..] from save slot slots[l]. Grid (per_lane, lanes), block 256.
extern "C" __global__ void conv_commit_lanes(
    const ConvCommitEntry* __restrict__ table, int per_lane, const int* __restrict__ slots
) {
    ConvCommitEntry e = table[blockIdx.y * per_lane + blockIdx.x];
    const uint4* src = e.saved + (size_t)slots[blockIdx.y] * e.vecs;
    for (int i = threadIdx.x; i < e.vecs; i += blockDim.x) e.cache[i] = src[i];
}

// =======================================================================================
// Multi-lane (batched multi-sequence) variants of the verify-block per-sequence ops: one
// launch covers every lane, each with its own state from a descriptor table. Each reuses
// the single-sequence body, so per-element arithmetic (and results) are unchanged.
// Chain blocks only; all lanes have `m_tokens` rows.
// =======================================================================================

// Short convs from a descriptor table. Grid (ceil(dim / 256), n_descs), block 256.
extern "C" __global__ void sconv_lanes_bf16(
    const SconvDesc* __restrict__ descs, int m_tokens, int dim, int head_dim
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const SconvDesc s = descs[blockIdx.y];
    if (s.dyn_w) sconv_rows<false, true>(s, m_tokens, dim, head_dim, nullptr, d);
    else sconv_rows<false, false>(s, m_tokens, dim, head_dim, nullptr, d);
}

struct ClipLaneDesc {
    ClipDesc c;
    const int* base_pos;
};

// qk_l2_clip_tree_bf16 (chain) from a descriptor table. Grid (max heads, m, n_descs), block 32.
extern "C" __global__ void qk_l2_clip_lanes_bf16(
    const ClipLaneDesc* __restrict__ descs, float eps, int n_floor, float alpha
) {
    const ClipLaneDesc dsc = descs[blockIdx.z];
    const ClipDesc c = dsc.c;
    int h = blockIdx.x;
    if (h >= c.n_heads) return;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    int base_pos = *dsc.base_pos;
    int head_dim = c.head_dim;
    uint16_t* xh = c.x + ((size_t)t * c.n_heads + h) * head_dim;
    const uint16_t* sh = c.scale ? (c.scale + h * head_dim) : nullptr;
    float sum_sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float out_scale = 1.0f;
    if (c.is_global) {
        float ratio = fmaxf((float)(base_pos + tree_depth(nullptr, t) + 1) / (float)n_floor, 1.0f);
        out_scale = 1.0f + alpha * logf(ratio);
    }
    float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrtf(sum_sq)) : 0.0f;
    float clip = fminf(1.0f, c.threshold / (norm + eps)) * out_scale;
    clip = __shfl_sync(0xFFFFFFFFu, clip, 0);
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(xh[i]) * clip;
        if (sh) v *= bf16_to_f32(sh[i]);
        xh[i] = f32_to_bf16(v);
    }
}

struct KvWriteLaneDesc {
    const uint16_t* k;
    const uint16_t* v;
    uint16_t* k_cache;
    uint16_t* v_cache;
    const int* base_pos;
    const int* page_table;   // nullptr: ring of kv_cap rows
    int kv_cap;
    int pad;
};

// kv_cache_write_batch / _paged from a descriptor table. Grid (ceil(kv_dim/256), m, lanes).
extern "C" __global__ void kv_cache_write_lanes_bf16(const KvWriteLaneDesc* __restrict__ descs, int kv_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    const KvWriteLaneDesc w = descs[blockIdx.z];
    int t = blockIdx.y;
    int p = *w.base_pos + t;
    int slot = w.page_table ? (w.page_table[p >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) + (p & (KV_PAGE_TOKENS - 1))
                            : p % w.kv_cap;
    size_t dst = (size_t)slot * kv_dim + i;
    size_t src = (size_t)t * kv_dim + i;
    w.k_cache[dst] = w.k[src];
    w.v_cache[dst] = w.v[src];
}

struct AttnLaneDesc {
    const uint16_t* q;
    const uint16_t* k_cache;
    const uint16_t* v_cache;
    const uint16_t* rel_bias;
    const int* base_pos;
    const int* page_table;   // nullptr: ring of kv_cap rows
    float* part_out;
    float* part_m;
    float* part_l;
    int kv_cap;
    int pad;
};

// attention_gqa_flash_splitk_v2 / _paged (chain) for every lane in one launch.
// Grid (num_kv_heads, num_splits, lanes), block 32 * G * m_tokens.
extern "C" __global__ void __launch_bounds__(768, 1) attention_splitk_lanes_f32(
    const AttnLaneDesc* __restrict__ descs,
    int m_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int window_size,
    int num_splits,
    float attn_scale
) {
    __shared__ Av2Smem sm;
    const AttnLaneDesc a = descs[blockIdx.z];
    attn_splitk_v2_body<false>(a.q, a.k_cache, a.v_cache, a.rel_bias, a.base_pos, m_tokens, num_q_heads,
        num_kv_heads, rel_extent, window_size, a.kv_cap, num_splits, attn_scale, a.part_out, a.part_m,
        a.part_l, nullptr, sm, a.page_table);
}
