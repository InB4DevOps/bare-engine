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

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    val = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) val = warp_reduce_sum(val);
    return val;
}

// 1. Tiled BF16 GEMM: out[m, n] = x[m, k] @ w[n, k].T + (bias ? bias[n] : 0)
// Grid: (ceil(n / 16), ceil(m / 16), 1), Block: (16, 16, 1)
extern "C" __global__ void vision_gemm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    int m,
    int k,
    int n,
    uint16_t* __restrict__ out
) {
    __shared__ float tileA[16][16];
    __shared__ float tileB[16][16];

    int col = blockIdx.x * 16 + threadIdx.x;
    int row = blockIdx.y * 16 + threadIdx.y;

    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 16) {
        int xk = k0 + threadIdx.x;
        int wk = k0 + threadIdx.y;
        tileA[threadIdx.y][threadIdx.x] = (row < m && xk < k)
            ? bf16_to_f32(__ldg(&x[(size_t)row * k + xk]))
            : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (col < n && wk < k)
            ? bf16_to_f32(__ldg(&w[(size_t)col * k + wk]))
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            acc += tileA[threadIdx.y][t] * tileB[t][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        if (bias) acc += bf16_to_f32(__ldg(&bias[col]));
        out[(size_t)row * n + col] = f32_to_bf16(acc);
    }
}

// 2. Add bilinear-interpolated 2D position embeddings & set CLS row 0
// Grid: (1 + h_native * w_native, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_pos_embed_cls_bf16(
    uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ pos_embed,
    const uint16_t* __restrict__ cls_embed,
    const uint16_t* __restrict__ cls_pos_embed,
    int h_native,
    int w_native,
    int grid_size,
    int width
) {
    int idx = blockIdx.x;
    if (idx == 0) {
        for (int c = threadIdx.x; c < width; c += blockDim.x) {
            float v = bf16_to_f32(cls_embed[c]) + bf16_to_f32(cls_pos_embed[c]);
            hidden[c] = f32_to_bf16(v);
        }
        return;
    }

    int patch = idx - 1;
    int py = patch / w_native;
    int px = patch % w_native;

    float cy = ((float)grid_size / (float)h_native) * ((float)py + 0.5f);
    float cx = ((float)grid_size / (float)w_native) * ((float)px + 0.5f);

    int gy_idx[2] = {0, 0};
    float wy[2] = {0.0f, 0.0f};
    int ny = 0;
    float sum_wy = 0.0f;
    for (int gy = 0; gy < grid_size; ++gy) {
        float w = 1.0f - fabsf(((float)gy + 0.5f) - cy);
        if (w > 0.0f) {
            if (ny < 2) {
                gy_idx[ny] = gy;
                wy[ny] = w;
                ++ny;
            }
            sum_wy += w;
        }
    }
    if (sum_wy > 0.0f) {
        wy[0] /= sum_wy;
        wy[1] /= sum_wy;
    }

    int gx_idx[2] = {0, 0};
    float wx[2] = {0.0f, 0.0f};
    int nx = 0;
    float sum_wx = 0.0f;
    for (int gx = 0; gx < grid_size; ++gx) {
        float w = 1.0f - fabsf(((float)gx + 0.5f) - cx);
        if (w > 0.0f) {
            if (nx < 2) {
                gx_idx[nx] = gx;
                wx[nx] = w;
                ++nx;
            }
            sum_wx += w;
        }
    }
    if (sum_wx > 0.0f) {
        wx[0] /= sum_wx;
        wx[1] /= sum_wx;
    }

    uint16_t* row = hidden + (size_t)idx * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float pe = 0.0f;
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                size_t p_off = ((size_t)gy_idx[iy] * grid_size + gx_idx[ix]) * width + c;
                pe += wy[iy] * wx[ix] * bf16_to_f32(__ldg(&pos_embed[p_off]));
            }
        }
        row[c] = f32_to_bf16(bf16_to_f32(row[c]) + pe);
    }
}

// 3. LayerNorm (two-pass FP32 mean + variance)
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_layernorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    int width,
    float eps,
    uint16_t* __restrict__ out
) {
    __shared__ float smem[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    int row = blockIdx.x;
    const uint16_t* xr = x + (size_t)row * width;
    uint16_t* orow = out + (size_t)row * width;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        sum += bf16_to_f32(xr[c]);
    }
    sum = block_reduce_sum(sum, smem);
    if (threadIdx.x == 0) s_mean = sum / (float)width;
    __syncthreads();

    float mean = s_mean;
    float var = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float d = bf16_to_f32(xr[c]) - mean;
        var += d * d;
    }
    var = block_reduce_sum(var, smem);
    if (threadIdx.x == 0) s_inv_std = rsqrtf(var / (float)width + eps);
    __syncthreads();

    float inv_std = s_inv_std;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float v = (bf16_to_f32(xr[c]) - mean) * inv_std;
        float w = bf16_to_f32(__ldg(&weight[c]));
        float b = bf16_to_f32(__ldg(&bias[c]));
        orow[c] = f32_to_bf16(v * w + b);
    }
}

// 4. 2D Interleaved RoPE on Q and K [seq_len, num_heads, head_dim]
// Grid: (ceil(seq_len * num_heads * (head_dim / 2) / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_rope_2d_bf16(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    int seq_len,
    int w_native,
    int num_heads,
    int head_dim
) {
    int half_d = head_dim >> 1;
    int quarter_d = head_dim >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * half_d;
    if (idx >= total) return;

    int pair = idx % half_d;
    int rem = idx / half_d;
    int h = rem % num_heads;
    int tok = rem / num_heads;

    int pos_y = 0;
    int pos_x = 0;
    if (tok > 0) {
        int p = tok - 1;
        pos_y = (p / w_native) + 1;
        pos_x = (p % w_native) + 1;
    }

    int coord = (pair < quarter_d) ? pos_x : pos_y;
    int freq_idx = (pair < quarter_d) ? pair : (pair - quarter_d);
    float freq = 1.0f / powf(10000.0f, (4.0f * (float)freq_idx) / (float)head_dim);
    float angle = (float)coord * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    size_t off = ((size_t)tok * num_heads + h) * head_dim + 2 * pair;

    float q0 = bf16_to_f32(q[off]);
    float q1 = bf16_to_f32(q[off + 1]);
    q[off]     = f32_to_bf16(q0 * c - q1 * s);
    q[off + 1] = f32_to_bf16(q0 * s + q1 * c);

    float k0 = bf16_to_f32(k[off]);
    float k1 = bf16_to_f32(k[off + 1]);
    k[off]     = f32_to_bf16(k0 * c - k1 * s);
    k[off + 1] = f32_to_bf16(k0 * s + k1 * c);
}

// 5. Bidirectional Full Self-Attention (1 warp per (head, query_pos))
// Grid: (num_heads, seq_len, 1), Block: (32, 1, 1), assumes head_dim == 64 (or <= 128)
extern "C" __global__ void vision_attn_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    int seq_len,
    int num_heads,
    int head_dim,
    float scale,
    uint16_t* __restrict__ out
) {
    int h = blockIdx.x;
    int t_q = blockIdx.y;
    int lane = threadIdx.x;

    const uint16_t* qr = q + ((size_t)t_q * num_heads + h) * head_dim;
    float q0 = (lane < head_dim) ? bf16_to_f32(qr[lane]) : 0.0f;
    float q1 = (lane + 32 < head_dim) ? bf16_to_f32(qr[lane + 32]) : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int t_k = 0; t_k < seq_len; ++t_k) {
        size_t kv_off = ((size_t)t_k * num_heads + h) * head_dim;
        const uint16_t* kr = k + kv_off;
        const uint16_t* vr = v + kv_off;

        float dot = 0.0f;
        if (lane < head_dim) dot += q0 * bf16_to_f32(__ldg(&kr[lane]));
        if (lane + 32 < head_dim) dot += q1 * bf16_to_f32(__ldg(&kr[lane + 32]));
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;

        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        acc0 = acc0 * alpha + ((lane < head_dim) ? p * bf16_to_f32(__ldg(&vr[lane])) : 0.0f);
        acc1 = acc1 * alpha + ((lane + 32 < head_dim) ? p * bf16_to_f32(__ldg(&vr[lane + 32])) : 0.0f);
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    uint16_t* orow = out + ((size_t)t_q * num_heads + h) * head_dim;
    if (lane < head_dim) orow[lane] = f32_to_bf16(acc0 * inv_l);
    if (lane + 32 < head_dim) orow[lane + 32] = f32_to_bf16(acc1 * inv_l);
}

// 6. Exact GELU in-place
extern "C" __global__ void vision_gelu_bf16(uint16_t* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]);
    x[i] = f32_to_bf16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// 7. LayerScale residual add: dst[r, c] += src[r, c] * gamma[c]
extern "C" __global__ void vision_layerscale_add_bf16(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ gamma,
    int rows,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * width) return;
    int c = idx % width;
    float v = bf16_to_f32(dst[idx]) + bf16_to_f32(src[idx]) * bf16_to_f32(__ldg(&gamma[c]));
    dst[idx] = f32_to_bf16(v);
}

// 8. Spatial 2x2 pool dropping CLS row 0: [1 + (rows*2)*(cols*2), width] -> [rows*cols, 4*width]
extern "C" __global__ void vision_spatial_pool_2x2_bf16(
    const uint16_t* __restrict__ hidden,
    int rows_grid,
    int cols_grid,
    int width,
    uint16_t* __restrict__ out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows_grid * cols_grid * 4 * width;
    if (idx >= total) return;

    int w = idx % width;
    int rem = idx / width;
    int sub = rem % 4;
    int tok = rem / 4;

    int r = tok / cols_grid;
    int c = tok % cols_grid;
    int dy = sub >> 1;
    int dx = sub & 1;

    int src_row = 1 + (r * 2 + dy) * (cols_grid * 2) + (c * 2 + dx);
    out[idx] = hidden[(size_t)src_row * width + w];
}
