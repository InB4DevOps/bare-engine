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

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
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

// 1. mix_rmsnorm: weighted sum of 4 target hidden taps + RMSNorm
extern "C" __global__ void mix_rmsnorm_bf16(
    const uint16_t* __restrict__ taps,
    const float* __restrict__ alpha,
    const uint16_t* __restrict__ weight,
    int hidden,
    float eps,
    uint16_t* __restrict__ out
) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    const uint16_t* rt = taps + (size_t)row * 4 * hidden;
    uint16_t* ro = out + (size_t)row * hidden;
    float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float m = bf16_to_f32(rt[0 * hidden + i]) * a0
                + bf16_to_f32(rt[1 * hidden + i]) * a1
                + bf16_to_f32(rt[2 * hidden + i]) * a2
                + bf16_to_f32(rt[3 * hidden + i]) * a3;
        sum_sq += m * m;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    float rstd = rsqrtf(sum_sq / (float)hidden + eps);

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float m = bf16_to_f32(rt[0 * hidden + i]) * a0
                + bf16_to_f32(rt[1 * hidden + i]) * a1
                + bf16_to_f32(rt[2 * hidden + i]) * a2
                + bf16_to_f32(rt[3 * hidden + i]) * a3;
        ro[i] = f32_to_bf16(m * rstd * bf16_to_f32(weight[i]));
    }
}

// 2. NeoX RoPE (half-split) in-place on [M, n_heads, head_dim]
extern "C" __global__ void rope_neox_bf16(
    uint16_t* __restrict__ x,
    int base_pos,
    int m_tokens,
    int n_heads,
    int head_dim,
    float rope_theta
) {
    int half = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_tokens * n_heads * half;
    if (idx >= total) return;

    int t = idx / (n_heads * half);
    int rem = idx % (n_heads * half);
    int h = rem / half;
    int d = rem % half;

    float pos = (float)(base_pos + t);
    float freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
    float angle = pos * freq;
    float c, s;
    sincosf(angle, &s, &c);

    uint16_t* xh = x + ((size_t)t * n_heads + h) * head_dim;
    float x0 = bf16_to_f32(xh[d]);
    float x1 = bf16_to_f32(xh[d + half]);
    xh[d]        = f32_to_bf16(x0 * c - x1 * s);
    xh[d + half] = f32_to_bf16(x1 * c + x0 * s);
}

// 3. DFlash Bidirectional-Block + Context Attention
// Grid: (num_q_heads, m_tokens=8), Block: 32
extern "C" __global__ void dspark_attn_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_ctx,
    const uint16_t* __restrict__ v_ctx,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk,
    int ctx_len,
    int blk_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int window_size,
    float attn_scale,
    uint16_t* __restrict__ out
) {
    int h = blockIdx.x;
    int t_tok = blockIdx.y;
    int lane = threadIdx.x & 31;
    int kv_h = h / (num_q_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;

    const uint16_t* qh = q + ((size_t)t_tok * num_q_heads + h) * head_dim;
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? (bf16_to_f32(qh[d]) * attn_scale) : 0.0f;
    }

    int ctx_start = (window_size > 0 && ctx_len > window_size) ? (ctx_len - window_size) : 0;
    float m = -1e30f;
    float l = 0.0f;

    // Context KV [ctx_start .. ctx_len)
    for (int t = ctx_start; t < ctx_len; ++t) {
        const uint16_t* kt = k_ctx + (size_t)t * kv_dim + kv_h * head_dim;
        const uint16_t* vt = v_ctx + (size_t)t * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < head_dim) dot += q_reg[j] * bf16_to_f32(kt[d]);
        }
        float score = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0);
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

    // Current block KV [0 .. blk_len) (bidirectional!)
    for (int t = 0; t < blk_len; ++t) {
        const uint16_t* kt = k_blk + (size_t)t * kv_dim + kv_h * head_dim;
        const uint16_t* vt = v_blk + (size_t)t * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < head_dim) dot += q_reg[j] * bf16_to_f32(kt[d]);
        }
        float score = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0);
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
    uint16_t* oh = out + ((size_t)t_tok * num_q_heads + h) * head_dim;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = lane + j * 32;
        if (d < head_dim) oh[d] = f32_to_bf16(acc[j] * inv_l);
    }
}

extern "C" __global__ void dspark_attn_flash_splitk_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_ctx,
    const uint16_t* __restrict__ v_ctx,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk,
    int ctx_len,
    int blk_len,
    int num_q_heads,
    int num_kv_heads,
    int window_size,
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
    if (t_tok >= blk_len) return;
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

    int ctx_start = (window_size > 0 && ctx_len > window_size) ? (ctx_len - window_size) : 0;
    int ctx_count = ctx_len - ctx_start;
    int total_kv = ctx_count + blk_len;
    int chunk = (total_kv + num_splits - 1) / num_splits;
    int t_begin = split * chunk;
    int t_end = min(total_kv, t_begin + chunk);

    float m = -1e30f;
    float l = 0.0f;

    __shared__ uint4 smem_k[16][16];
    __shared__ uint4 smem_v[16][16];

    for (int t_tile = t_begin; t_tile < t_end; t_tile += 16) {
        int tile_len = min(16, t_end - t_tile);
        int total_vec = tile_len * 16;
        for (int idx = threadIdx.x; idx < 2 * total_vec; idx += blockDim.x) {
            bool is_v = idx >= total_vec;
            int idx2 = is_v ? (idx - total_vec) : idx;
            int ti = idx2 >> 4;
            int vi = idx2 & 15;
            int kv_idx = t_tile + ti;
            const uint16_t* base_ptr;
            if (kv_idx < ctx_count) {
                int t = ctx_start + kv_idx;
                base_ptr = (is_v ? v_ctx : k_ctx) + (size_t)t * kv_dim + kv_h * 128;
            } else {
                int b = kv_idx - ctx_count;
                base_ptr = (is_v ? v_blk : k_blk) + (size_t)b * kv_dim + kv_h * 128;
            }
            uint4 val = __ldg(reinterpret_cast<const uint4*>(base_ptr) + vi);
            if (is_v) smem_v[ti][vi] = val;
            else smem_k[ti][vi] = val;
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            const uint2* sm_k2 = reinterpret_cast<const uint2*>(smem_k[ti]);
            uint2 kv = sm_k2[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float2 k0 = __bfloat1622float2(kp[0]);
            float2 k1 = __bfloat1622float2(kp[1]);
            float dot = q_reg[0] * k0.x + q_reg[1] * k0.y + q_reg[2] * k1.x + q_reg[3] * k1.y;
            float score = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0);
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

extern "C" __global__ void dspark_attn_splitk_reduce_bf16(
    const float* __restrict__ part_out,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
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
    uint16_t* oh = out + ((size_t)t_tok * num_q_heads + h) * 128;
    int d0 = lane * 4;
    oh[d0 + 0] = f32_to_bf16(sum_v.x * inv_l);
    oh[d0 + 1] = f32_to_bf16(sum_v.y * inv_l);
    oh[d0 + 2] = f32_to_bf16(sum_v.z * inv_l);
    oh[d0 + 3] = f32_to_bf16(sum_v.w * inv_l);
}

// 4. SwiGLU: silu(gate) * up
extern "C" __global__ void swiglu_bf16(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    int n,
    uint16_t* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    out[i] = f32_to_bf16((g * sigmoidf(g)) * u);
}

// 5a. MarkovHead RNN concat: out_concat = [state, w1[prev_tok], hidden, f_rnn]
extern "C" __global__ void dspark_rnn_concat_bf16(
    const uint16_t* __restrict__ state,
    const int* __restrict__ prev_tok_ptr,
    const uint16_t* __restrict__ markov_w1,
    const uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ f_rnn,
    int rank,
    int hidden_size,
    uint16_t* __restrict__ out_concat
) {
    int total_k = 2 * rank + 2 * hidden_size;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_k) return;
    if (i < rank) {
        out_concat[i] = state[i];
    } else if (i < 2 * rank) {
        int prev_tok_id = *prev_tok_ptr;
        out_concat[i] = markov_w1[(size_t)prev_tok_id * rank + (i - rank)];
    } else if (i < 2 * rank + hidden_size) {
        out_concat[i] = hidden[i - 2 * rank];
    } else {
        out_concat[i] = f_rnn[i - 2 * rank - hidden_size];
    }
}

// 5b. MarkovHead RNN gates: apply bias + update state & latent
extern "C" __global__ void dspark_rnn_gates_bf16(
    const uint16_t* __restrict__ proj,
    const uint16_t* __restrict__ rnn_proj_b,
    const uint16_t* __restrict__ state,
    int rank,
    uint16_t* __restrict__ new_state,
    uint16_t* __restrict__ latent
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rank) return;
    float g_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj[i]) + bf16_to_f32(rnn_proj_b[i])));
    float c_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj[rank + i]) + bf16_to_f32(rnn_proj_b[rank + i])));
    float o_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj[2 * rank + i]) + bf16_to_f32(rnn_proj_b[2 * rank + i])));

    float gate = bf16_to_f32(f32_to_bf16(sigmoidf(g_raw)));
    float kept = bf16_to_f32(f32_to_bf16(gate * bf16_to_f32(state[i])));
    float one_minus = bf16_to_f32(f32_to_bf16(1.0f - gate));
    float th_c = bf16_to_f32(f32_to_bf16(tanhf(c_raw)));
    float blend = bf16_to_f32(f32_to_bf16(one_minus * th_c));

    new_state[i] = f32_to_bf16(kept + blend);
    latent[i] = f32_to_bf16(tanhf(o_raw));
}

// 6. Precompute fold_w = unembed @ hidden_out_w via 16x16 shared-memory tiled GEMM
// Grid: (ceil(rank / 16), ceil(vocab_size / 16), 1), Block: (16, 16, 1)
extern "C" __global__ void dspark_fold_precompute_bf16(
    const uint16_t* __restrict__ unembed,
    const uint16_t* __restrict__ hidden_out_w,
    int vocab_size,
    int hidden_size,
    int rank,
    uint16_t* __restrict__ fold_w
) {
    __shared__ float tileA[16][16];
    __shared__ float tileB[16][16];

    int r = blockIdx.x * 16 + threadIdx.x;
    int v = blockIdx.y * 16 + threadIdx.y;

    float acc = 0.0f;
    for (int k0 = 0; k0 < hidden_size; k0 += 16) {
        int hk = k0 + threadIdx.x;
        int vk = k0 + threadIdx.y;
        tileA[threadIdx.y][threadIdx.x] = (v < vocab_size && hk < hidden_size)
            ? bf16_to_f32(unembed[(size_t)v * hidden_size + hk])
            : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (vk < hidden_size && r < rank)
            ? bf16_to_f32(hidden_out_w[(size_t)vk * rank + r])
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (v < vocab_size && r < rank) {
        fold_w[(size_t)v * rank + r] = f32_to_bf16(acc);
    }
}

// 7. Combine base_logits + latent @ fold_w.T + fold_b -> out_logits
// 4 threads per vocab row (64 rows per 256-thread CTA)
extern "C" __global__ void dspark_step_logits_f32(
    const float* __restrict__ base_logits,
    const uint16_t* __restrict__ latent,
    const uint16_t* __restrict__ fold_w,
    const float* __restrict__ fold_b,
    int vocab_size,
    int unpadded_vocab_size,
    int rank,
    float* __restrict__ out_logits
) {
    __shared__ float slat[256];
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        slat[i] = bf16_to_f32(latent[i]);
    }
    __syncthreads();

    int tid = threadIdx.x;
    int sub = tid & 3;
    int v = blockIdx.x * 64 + (tid >> 2);
    if (v >= vocab_size) return;
    if (v >= unpadded_vocab_size) {
        if (sub == 0) out_logits[v] = -INFINITY;
        return;
    }

    const uint4* f8 = reinterpret_cast<const uint4*>(fold_w + (size_t)v * rank);
    int r8 = rank >> 3;
    float acc = 0.0f;
    for (int i = sub; i < r8; i += 4) {
        uint4 fv = __ldg(&f8[i]);
        const __nv_bfloat162* fp2 = reinterpret_cast<const __nv_bfloat162*>(&fv);
        int base = i << 3;
        float2 f0 = __bfloat1622float2(fp2[0]);
        float2 f1 = __bfloat1622float2(fp2[1]);
        float2 f2 = __bfloat1622float2(fp2[2]);
        float2 f3 = __bfloat1622float2(fp2[3]);
        acc += slat[base + 0] * f0.x + slat[base + 1] * f0.y
             + slat[base + 2] * f1.x + slat[base + 3] * f1.y
             + slat[base + 4] * f2.x + slat[base + 5] * f2.y
             + slat[base + 6] * f3.x + slat[base + 7] * f3.y;
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (sub == 0) {
        out_logits[v] = base_logits[v] + acc + fold_b[v];
    }
}

// 8. Pre-quantize fold_w [vocab_size, rank] BF16 -> symmetric per-row INT8 + f32 scale
// 1 warp per vocab row
extern "C" __global__ void dspark_quantize_fold_i8(
    const uint16_t* __restrict__ fold_w_bf16,
    int vocab_size,
    int rank,
    int8_t* __restrict__ fold_w_i8,
    float* __restrict__ fold_w_scale
) {
    int v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (v >= vocab_size) return;

    const uint16_t* row = fold_w_bf16 + (size_t)v * rank;
    float amax = 0.0f;
    for (int i = lane; i < rank; i += 32) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(row[i])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) fold_w_scale[v] = scale;

    int8_t* out_row = fold_w_i8 + (size_t)v * rank;
    for (int i = lane; i < rank; i += 32) {
        float q = rintf(bf16_to_f32(row[i]) * inv_scale);
        q = fminf(127.0f, fmaxf(-127.0f, q));
        out_row[i] = static_cast<int8_t>(q);
    }
}

// 9. Combine base_logits + latent @ fold_w_i8.T * scale + fold_b -> out_logits
// 16 threads per vocab row (16 rows per 256-thread CTA), 16-byte int4 coalesced loads
extern "C" __global__ void dspark_step_logits_i8_f32(
    const float* __restrict__ base_logits,
    const uint16_t* __restrict__ latent,
    const int8_t* __restrict__ fold_w_i8,
    const float* __restrict__ fold_w_scale,
    const float* __restrict__ fold_b,
    int vocab_size,
    int unpadded_vocab_size,
    int rank,
    float* __restrict__ out_logits
) {
    __shared__ float slat[256];
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        slat[i] = bf16_to_f32(latent[i]);
    }
    __syncthreads();

    int tid = threadIdx.x;
    int sub = tid & 15;
    int v = blockIdx.x * 16 + (tid >> 4);
    if (v >= vocab_size) return;
    if (v >= unpadded_vocab_size) {
        if (sub == 0) out_logits[v] = -INFINITY;
        return;
    }

    const int4* f16 = reinterpret_cast<const int4*>(fold_w_i8 + (size_t)v * rank);
    int r16 = rank >> 4;
    float acc = 0.0f;
    for (int i = sub; i < r16; i += 16) {
        int4 fv = __ldg(&f16[i]);
        const int8_t* fb = reinterpret_cast<const int8_t*>(&fv);
        int base = i << 4;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc += slat[base + j] * static_cast<float>(fb[j]);
        }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (sub == 0) {
        out_logits[v] = base_logits[v] + acc * fold_w_scale[v] + fold_b[v];
    }
}
