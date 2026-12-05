// Long causal attention. Four warps share the same K/V tile; each warp
// computes sixteen queries. Rows are packed in absolute (token, GQA head)
// order, so a query occupies the same MMA row in prefill and serial decode.
namespace {
__device__ __forceinline__ float flash_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t flash_pair(float a, float b) {
    auto pair = __floats2bfloat162_rn(a, b);
    return __bfloat16_as_ushort(pair.x) | (uint32_t(__bfloat16_as_ushort(pair.y)) << 16);
}

__device__ __forceinline__ uint32_t flash_unpack2(uint16_t bits) {
    __nv_fp8x2_e4m3 x;
    x.__x = bits;
    const float2 f = float2(x);
    return flash_pair(f.x, f.y);
}

__device__ __forceinline__ uint4 flash_unpack8(uint2 x) {
    return make_uint4(flash_unpack2(x.x), flash_unpack2(x.x >> 16),
                      flash_unpack2(x.y), flash_unpack2(x.y >> 16));
}

__device__ __forceinline__ void flash_mma(float (&c)[4], uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}

template <bool Transpose>
__device__ __forceinline__ uint2 flash_load(const uint4* p) {
    uint2 b;
    uint32_t addr = __cvta_generic_to_shared(p);
    if constexpr (Transpose)
        asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
            : "=r"(b.x), "=r"(b.y) : "r"(addr) : "memory");
    else
        asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
            : "=r"(b.x), "=r"(b.y) : "r"(addr) : "memory");
    return b;
}
}  // namespace

extern "C" __global__ void qwen35_flash(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, uint32_t rows, float* partials, const __nv_bfloat16* v_scale
) {
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, group = lane / 4, sub = lane % 4;
    const unsigned kv = blockIdx.y / 4, split = blockIdx.y % 4;
    const size_t first = size_t(position) * 6;
    const size_t base = first / 64 * 64 + size_t(blockIdx.x) * 64;
    const size_t index = base + warp * 16 + group;
    uint32_t q[16][4];
    size_t visible[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t head = index + r * 8;
        visible[r] = head / 6 + 1;
        const size_t safe = min(max(head, first), first + size_t(rows) * 6 - 1);
        const auto* src = query + ((safe / 6 - position) * 24 + kv * 6 + safe % 6) * 128 + sub;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            q[d][r] = src[d * 8]; q[d][r + 2] = src[d * 8 + 4];
        }
    }
    const size_t end = (base + 63) / 6 + 1;
    const float vs = float(*v_scale);
    const float scale = (__fdiv_rn(float(*k_scale), vs) * vs) / 16.f;
    constexpr float log2e = 1.4426950408889634f;
    float maxima[2] = {-INFINITY, -INFINITY}, denom[4] = {}, output[32][4] = {};
    float hints[4][2];
    for (auto& hint : hints) hint[0] = hint[1] = -INFINITY;
    __shared__ uint4 staged[64][32];
    for (size_t block = split * 256; block < end; block += 4 * 256) {
      for (int stripe = 0; stripe < 4 && block + stripe * 64 < end; ++stripe) {
        const size_t start = block + stripe * 64;
#pragma unroll
        for (int i = t; i < 64 * 32; i += 128) {
            int row = i / 32, chunk = i % 32;
            size_t pos = start + row;
            size_t offset = (pos * 4 + kv) * 32 + chunk;
            uint2 zero = make_uint2(0, 0);
            staged[row][chunk ^ (row % 8)] = flash_unpack8(pos < size_t(position) + rows ? keys[offset] : zero);
        }
        __syncthreads();
        float scores[8][4] = {};
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint2 k = flash_load<false>(&staged[n * 8 + lane % 8][(2 * d + lane / 8 % 2) ^ (lane % 8)]);
                flash_mma(scores[n], q[d][0], q[d][1], q[d][2], q[d][3], k);
            }
        }
        __syncthreads();
        for (int i = t; i < 64 * 32; i += 128) {
            int row = i / 32, chunk = i % 32;
            size_t pos = start + row;
            size_t offset = (pos * 4 + kv) * 32 + chunk;
            staged[row][chunk ^ (row % 8)] = flash_unpack8(pos < size_t(position) + rows ? values[offset] : make_uint2(0, 0));
        }
        __syncthreads();
        uint32_t probabilities[8][2];
        float tile_scale[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = hints[stripe][r];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    scores[n][r * 2 + j] = start + n * 8 + sub * 2 + j < visible[r]
                        ? scores[n][r * 2 + j] * scale : -INFINITY;
                    m = fmaxf(m, scores[n][r * 2 + j]);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            const float m_scaled = fmaxf(m * log2e, -3.402823466e38f);
            float updated = fmaxf(m, maxima[r]);
            const float old = updated == maxima[r] ? 1.f : __expf(maxima[r] - updated);
            tile_scale[r] = m == updated ? 1.f : __expf(m - updated);
            hints[stripe][r] = maxima[r] = updated;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                denom[r * 2 + j] *= old;
#pragma unroll
                for (int c = 0; c < 32; ++c) output[c][r * 2 + j] *= old;
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                float a = flash_exp2(fmaf(scores[n][r * 2], log2e, -m_scaled));
                float b = flash_exp2(fmaf(scores[n][r * 2 + 1], log2e, -m_scaled));
                probabilities[n][r] = flash_pair(a, b);
            }
        }
        float mass[4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            auto a = probabilities[2 * k], b = probabilities[2 * k + 1];
            flash_mma(mass, a[0], a[1], b[0], b[1], make_uint2(0x3f803f80, 0x3f803f80));
            for (int r = 0; r < 2; ++r) {
                __nv_bfloat162 s = __float2bfloat162_rn(tile_scale[r]);
                __nv_bfloat162 x = __hmul2(__halves2bfloat162(__ushort_as_bfloat16(a[r]), __ushort_as_bfloat16(a[r] >> 16)), s);
                __nv_bfloat162 y = __hmul2(__halves2bfloat162(__ushort_as_bfloat16(b[r]), __ushort_as_bfloat16(b[r] >> 16)), s);
                a[r] = __bfloat16_as_ushort(x.x) | (uint32_t(__bfloat16_as_ushort(x.y)) << 16);
                b[r] = __bfloat16_as_ushort(y.x) | (uint32_t(__bfloat16_as_ushort(y.y)) << 16);
            }
#pragma unroll
            for (int c = 0; c < 32; ++c) {
                uint2 v = flash_load<true>(&staged[k * 16 + lane % 16][c ^ (lane % 8)]);
                flash_mma(output[c], a[0], a[1], b[0], b[1], v);
            }
        }
        for (int j = 0; j < 4; ++j) denom[j] += __fmul_rn(mass[j], tile_scale[j / 2]);
        __syncthreads();
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t head = index + r * 8;
        if (head < first || head >= first + size_t(rows) * 6) continue;
        float* out = partials + (((head / 6 - position) * 24 + kv * 6 + head % 6) * 4 + split) * 258;
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            out[c * 8 + sub * 2] = output[c][r * 2];
            out[c * 8 + sub * 2 + 1] = output[c][r * 2 + 1];
        }
        if (sub == 0) { out[256] = maxima[r]; out[257] = denom[r * 2]; }
    }
}
