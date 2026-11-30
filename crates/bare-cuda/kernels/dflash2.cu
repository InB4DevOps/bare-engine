#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float val) {
    __nv_bfloat16 b = __float2bfloat16(val);
    return __nv_bfloat16_raw(b).x;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& idx) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_v = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        int32_t other_i = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (other_v > val || (other_v == val && other_i < idx)) {
            val = other_v;
            idx = other_i;
        }
    }
}

// GroupedDynamicCausalConv (kernel_size = 2, causal left-pad by 1 within sequence/block).
// base_kernel: [2, 2, D] BF16 (dim 0: stage 0=prepare / 1=finish, dim 1: tap 0=curr / 1=prev)
// delta_w:     [N, 2, 2, G] BF16 (G = D / group_size)
// x:           [N, D] BF16
// out:         [N, D] BF16
extern "C" __global__ void dflash2_dyn_conv_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ base_kernel,
    const uint16_t* __restrict__ delta_w,
    int N,
    int D,
    int G,
    int group_size,
    int stage
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (d >= D || i >= N) return;

    int g = d / group_size;
    int base_off0 = (stage * 2 + 0) * D + d;
    int base_off1 = (stage * 2 + 1) * D + d;
    int dw_off0 = ((i * 2 + stage) * 2 + 0) * G + g;
    int dw_off1 = ((i * 2 + stage) * 2 + 1) * G + g;

    float w0 = bf16_to_f32(base_kernel[base_off0]) + bf16_to_f32(delta_w[dw_off0]);
    float x0 = bf16_to_f32(x[i * D + d]);
    float acc = w0 * x0;

    if (i > 0) {
        float w1 = bf16_to_f32(base_kernel[base_off1]) + bf16_to_f32(delta_w[dw_off1]);
        float x1 = bf16_to_f32(x[(i - 1) * D + d]);
        acc += w1 * x1;
    }

    out[i * D + d] = f32_to_bf16(acc);
}

// Stage 1 of exact Top-16 over [M, V] F32 logits.
// Grid: (num_chunks, M, 1), Block: (256, 1, 1).
// Each thread holds up to 16 elements in registers (so num_chunks * 256 * 16 >= V).
// For V = 200057 and num_chunks = 64, 64 * 256 = 16384 threads -> <= 13 elems/thread.
extern "C" __global__ void dflash2_topk16_stage1_f32(
    float* __restrict__ stage1_vals,    // [M, num_chunks, 16]
    int32_t* __restrict__ stage1_ids,   // [M, num_chunks, 16]
    const float* __restrict__ logits,   // [M, V]
    int V,
    int num_chunks
) {
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    constexpr int MAX_LOCAL = 16;
    float local_v[MAX_LOCAL];
    int32_t local_i[MAX_LOCAL];

    int chunk_size = (V + num_chunks - 1) / num_chunks;
    int start = chunk * chunk_size;
    int end = start + chunk_size;
    if (end > V) end = V;

    const float* row_ptr = logits + (size_t)row * (size_t)V;
    int count = 0;
    for (int idx = start + tid; idx < end && count < MAX_LOCAL; idx += blockDim.x) {
        local_v[count] = row_ptr[idx];
        local_i[count] = idx;
        count++;
    }
    for (int c = count; c < MAX_LOCAL; ++c) {
        local_v[c] = -INFINITY;
        local_i[c] = INT32_MAX;
    }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t chosen_id;

    int out_base = (row * num_chunks + chunk) * 16;

    for (int k = 0; k < 16; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            float v = local_v[c];
            int32_t id = local_i[c];
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        warp_reduce_argmax(best_v, best_i);
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem_i[lane] : INT32_MAX;
            warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                stage1_vals[out_base + k] = wv;
                stage1_ids[out_base + k] = wi;
                chosen_id = wi;
            }
        }
        __syncthreads();

        int32_t target = chosen_id;
        for (int c = 0; c < count; ++c) {
            if (local_i[c] == target) {
                local_v[c] = -INFINITY;
            }
        }
    }
}

// Stage 2 of exact Top-16: reduce [M, num_chunks * 16] -> [M, 16].
// Grid: (M, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void dflash2_topk16_stage2_f32(
    float* __restrict__ top_vals,           // [M, 16]
    int32_t* __restrict__ top_ids,          // [M, 16]
    const float* __restrict__ stage1_vals,  // [M, num_chunks * 16]
    const int32_t* __restrict__ stage1_ids, // [M, num_chunks * 16]
    int num_candidates
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    constexpr int MAX_LOCAL = 8;
    float local_v[MAX_LOCAL];
    int32_t local_i[MAX_LOCAL];

    const float* in_v = stage1_vals + (size_t)row * (size_t)num_candidates;
    const int32_t* in_i = stage1_ids + (size_t)row * (size_t)num_candidates;

    int count = 0;
    for (int idx = tid; idx < num_candidates && count < MAX_LOCAL; idx += blockDim.x) {
        local_v[count] = in_v[idx];
        local_i[count] = in_i[idx];
        count++;
    }
    for (int c = count; c < MAX_LOCAL; ++c) {
        local_v[c] = -INFINITY;
        local_i[c] = INT32_MAX;
    }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t chosen_id;

    int out_base = row * 16;

    for (int k = 0; k < 16; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = INT32_MAX;
        for (int c = 0; c < count; ++c) {
            float v = local_v[c];
            int32_t id = local_i[c];
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        warp_reduce_argmax(best_v, best_i);
        if (lane == 0) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < 8) ? smem_v[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem_i[lane] : INT32_MAX;
            warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                top_vals[out_base + k] = wv;
                top_ids[out_base + k] = wi;
                chosen_id = wi;
            }
        }
        __syncthreads();

        int32_t target = chosen_id;
        for (int c = 0; c < count; ++c) {
            if (local_i[c] == target) {
                local_v[c] = -INFINITY;
            }
        }
    }
}

// Sequential CandidateSelector over M = B - 1 draft steps (1 block of 256 threads).
// out_tokens[0] must already contain the anchor token.
// Fills out_tokens[1..M] and optionally out_scores[M, 16] (if out_scores != nullptr).
// Assumes rank R == 256 and top_k <= 16.
extern "C" __global__ void dflash2_select_step_f32(
    int32_t* __restrict__ out_tokens,     // [M + 1]
    float* __restrict__ out_scores,       // [M, 16] or nullptr
    const int32_t* __restrict__ top_ids,  // [M, 16]
    const float* __restrict__ top_vals,   // [M, 16]
    const uint16_t* __restrict__ h_proj,  // [M, 256] BF16
    const uint16_t* __restrict__ pred_cb, // [V_pad, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V_pad, 256] BF16
    float softcap,
    int M
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_q[256];
    __shared__ float cand_scores[16];
    __shared__ int32_t prev_token;

    if (tid == 0) {
        prev_token = out_tokens[0];
    }
    __syncthreads();

    for (int p = 0; p < M; ++p) {
        int32_t prev = prev_token;
        // tid in 0..255 loads one rank element
        float q = bf16_to_f32(pred_cb[(size_t)prev * 256 + tid]) *
                  bf16_to_f32(h_proj[(size_t)p * 256 + tid]);
        smem_q[tid] = q;
        __syncthreads();

        // 8 warps handle 2 candidates each (j = warp, warp + 8)
        for (int pass = 0; pass < 2; ++pass) {
            int j = warp + pass * 8;
            int32_t cand = top_ids[p * 16 + j];
            float dot = 0.0f;
            const uint16_t* s_row = succ_cb + (size_t)cand * 256;
            for (int k = 0; k < 8; ++k) {
                int r = lane + k * 32;
                dot += smem_q[r] * bf16_to_f32(s_row[r]);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float score = top_vals[p * 16 + j] + dot;
                if (softcap > 0.0f) {
                    score = softcap * tanhf(score / softcap);
                }
                cand_scores[j] = score;
                if (out_scores != nullptr) {
                    out_scores[p * 16 + j] = score;
                }
            }
        }
        __syncthreads();

        if (warp == 0) {
            float v = (lane < 16) ? cand_scores[lane] : -INFINITY;
            int32_t id = (lane < 16) ? top_ids[p * 16 + lane] : INT32_MAX;
            warp_reduce_argmax(v, id);
            if (lane == 0) {
                out_tokens[p + 1] = id;
                prev_token = id;
            }
        }
        __syncthreads();
    }
}

// Fill block embeddings [B, D]: row 0 = embed[anchor_token], rows 1..B-1 = embed[mask_token].
extern "C" __global__ void dflash2_mask_embed_fill_bf16(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ embed_table,
    int32_t anchor_token,
    int32_t mask_token,
    int B,
    int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= D || b >= B) return;
    int32_t tok = (b == 0) ? anchor_token : mask_token;
    out[(size_t)b * (size_t)D + d] = embed_table[(size_t)tok * (size_t)D + d];
}
