#include <type_traits>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "nvfp4_mma.cuh"

struct PromptIds { uint32_t ids[512]; };
extern "C" __global__ void qwen35_embed_prompt(const uint4 *table, uint4 *out,
                                               const __grid_constant__ PromptIds prompt) {
    constexpr int stride = 5120 * 2 / sizeof(uint4);
    auto src = table + size_t(prompt.ids[blockIdx.x]) * stride;
    auto dst = out + size_t(blockIdx.x) * stride;
    for (int i = threadIdx.x; i < stride; i += blockDim.x) dst[i] = src[i];
}

// BF16 -> E4M3. Unlike the weight-only FP8 path this is dynamic token
// quantization, including vLLM's minimum scale for tiny (and zero) rows.
extern "C" __global__ void qwen35_quant_fp8(
    const __nv_bfloat16* x, uint8_t* q, float* scales, uint32_t k
) {
    size_t base = (size_t)blockIdx.x * k;
    float amax = 0;
    for (size_t j = threadIdx.x; j < k; j += blockDim.x)
        amax = fmaxf(amax, fabsf(__bfloat162float(x[base + j])));
    for (int d = 16; d; d >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    __shared__ float maxima[4];
    if (threadIdx.x % 32 == 0) maxima[threadIdx.x / 32] = amax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    float scale = fmaxf(row_max / 448.f, 1.f / (448.f * 512.f));
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
    for (size_t j = threadIdx.x; j < k; j += blockDim.x) {
        q[base + j] = __nv_cvt_float_to_fp8(__bfloat162float(x[base + j]) / scale,
                                             __NV_SATFINITE, __NV_E4M3);
    }
}

extern "C" __global__ void qwen35_quant_fp8_vector(const __nv_bfloat16 *x, uint8_t *q, float *scales,
                                                   uint32_t k) {
    const size_t base = (size_t)blockIdx.x * k;
    const auto *in = reinterpret_cast<const __nv_bfloat162 *>(x + base);
    auto *out = reinterpret_cast<__nv_fp8x2_storage_t *>(q + base);
    float amax = 0;
    for (uint32_t j = threadIdx.x; j < k / 2; j += blockDim.x) {
        float2 v = __bfloat1622float2(in[j]);
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    for (int d = 16; d; d >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    __shared__ float maxima[8];
    if (threadIdx.x % 32 == 0)
        maxima[threadIdx.x / 32] = amax;
    __syncthreads();
    float row_max = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        row_max = fmaxf(row_max, maxima[i]);
    float scale = fmaxf(row_max / 448.f, 1.f / (448.f * 512.f));
    if (threadIdx.x == 0)
        scales[blockIdx.x] = scale;
    for (uint32_t j = threadIdx.x; j < k / 2; j += blockDim.x) {
        float2 v = __bfloat1622float2(in[j]);
        out[j] = __nv_cvt_float2_to_fp8x2(make_float2(v.x / scale, v.y / scale), __NV_SATFINITE, __NV_E4M3);
    }
}

// A single 5120- or 6144-wide row fits in one CTA with four BF16 pairs
// per thread. Keep the pairs live through the reduction instead of reloading.
extern "C" __global__ void qwen35_quant_fp8_one(
    const __nv_bfloat162 *in, __nv_fp8x2_storage_t *out, float *scales, uint32_t k
) {
    const int t = threadIdx.x, lane = t % 32;
    float2 values[4];
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 v = __bfloat1622float2(in[j * blockDim.x + t]);
        values[j] = v;
        peak = fmaxf(peak, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    // fmaxf starting from zero excludes NaNs. Nonnegative floats have
    // the same ordering as their unsigned bits, including +infinity.
    __shared__ unsigned maxima[24];
    unsigned bits = __reduce_max_sync(0xffffffff, __float_as_uint(peak));
    if (lane == 0) maxima[t / 32] = bits;
    __syncthreads();
    bits = lane < k / 256 ? maxima[lane] : 0;
    const float row_max = __uint_as_float(__reduce_max_sync(0xffffffff, bits));
    const float scale = fmaxf(row_max / 448.f, 1.f / (448.f * 512.f));
    if (t == 0) *scales = scale;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 v = values[j];
        out[j * blockDim.x + t] = __nv_cvt_float2_to_fp8x2(
            make_float2(v.x / scale, v.y / scale), __NV_SATFINITE, __NV_E4M3);
    }
}

__device__ __forceinline__ float reciprocal_ftz(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Each thread packs one group. Preserve the native quantizer's reciprocal
// sequence: x * rcp(sf * rcp(global)) can break E2M1 midpoint ties differently
// from x * global / sf. A scale that rounds down to zero clears the group.
extern "C" __global__ void qwen35_quant_nvfp4(
    const __nv_bfloat16* x, uint8_t* q, uint8_t* scales, uint32_t k, const float* input_global
) {
    uint32_t group = blockIdx.y * blockDim.x + threadIdx.x;
    if (group >= k / 16) return;
    size_t idx = (size_t)blockIdx.x * (k / 16) + group;
    float vals[16], amax = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __bfloat162float(x[idx * 16 + i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    float global = *input_global;
    __nv_fp8_e4m3 sf(global * (amax * reciprocal_ftz(6.f)));
    scales[idx] = sf.__x;
    float mul = sf.__x ? reciprocal_ftz(float(sf) * reciprocal_ftz(global)) : 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair = make_float2(vals[2*i] * mul, vals[2*i+1] * mul);
        q[idx * 8 + i] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
    }
}

// Gate, up and down have the same number of 16-scale fragments. Most
// groups of eight adjacent fragments span at most 32 E4M3 byte values.
// Keep the low nibbles and fifth bits in separate coalesced streams.
struct ScaleCache {
    static constexpr int count = 5120 * 17408 / 256;
    uint2 low[count];
    uint16_t high[count];
    uint8_t base[count / 8];
    const uint4 *original;
};
static_assert(sizeof(ScaleCache) == ScaleCache::count * 10 + ScaleCache::count / 8 + 8);

extern "C" __global__ void qwen35_cache_scales(const uint4 *src, ScaleCache *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) dst->original = src;
    uint4 v = src[i];
    unsigned lo = 255, hi = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        unsigned b = reinterpret_cast<const uint8_t *>(&v)[j];
        lo = min(lo, b);
        hi = max(hi, b);
    }
#pragma unroll
    for (int d = 4; d; d >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffff, lo, d));
        hi = max(hi, __shfl_xor_sync(0xffffffff, hi, d));
    }
    if (i % 8 == 0) dst->base[i / 8] = hi - lo > 31 ? 255 : lo;
    unsigned b = lo * 0x01010101u;
    unsigned x = v.x - b, y = v.y - b, z = v.z - b, w = v.w - b;
    dst->low[i] = make_uint2((x & 0x0f0f0f0f) | ((y & 0x0f0f0f0f) << 4),
                             (z & 0x0f0f0f0f) | ((w & 0x0f0f0f0f) << 4));
    unsigned h = ((x & 0x10101010) >> 4) | ((y & 0x10101010) >> 3)
               | ((z & 0x10101010) >> 2) | ((w & 0x10101010) >> 1);
    dst->high[i] = __byte_perm(h | (h >> 4), 0, 0x4420);
}

__device__ __forceinline__ uint4 decode_scales(const void *p, int i) {
    auto cache = static_cast<const ScaleCache *>(p);
    uint2 a = cache->low[i];
    unsigned bits = cache->high[i], base = cache->base[i / 8];
    if (base == 255) return cache->original[i];
    unsigned h = __byte_perm(bits, bits >> 4, 0x5140);
    unsigned b = base * 0x01010101u;
    return make_uint4(b + ((a.x & 0x0f0f0f0f) | ((h << 4) & 0x10101010)),
                      b + (((a.x >> 4) & 0x0f0f0f0f) | ((h << 3) & 0x10101010)),
                      b + ((a.y & 0x0f0f0f0f) | ((h << 2) & 0x10101010)),
                      b + (((a.y >> 4) & 0x0f0f0f0f) | ((h << 1) & 0x10101010)));
}

// Each lane owns four matrix elements of a 16x8 output tile. Both native
// instructions consume 32 packed bytes of each A/B row per K step (four
// lane groups reading four bytes at a time in each 16-byte half).
template <bool NVFP4, bool Interleaved = false, bool Paired = false, int Groups = 1, bool TiledScales = false, bool Cached = false>
__device__ void projection(const uint32_t *aq, const uint32_t *w, const void *as, const void *ws,
                           const float *input_global, const float *weight_global, uint32_t m, uint32_t k,
                           uint32_t n, void *out, int wide, uint32_t first_block = 0) {
    uint32_t lane = threadIdx.x % 32, group = lane / 4, sub = lane % 4;
    uint32_t m0 = blockIdx.x * 16;
    uint32_t n0 = ((blockIdx.y - first_block) * 4 + threadIdx.x / 32) * 8;
    if (n0 >= n) return;  // entire warp
    uint32_t row0 = min(m0 + group, m - 1);
    uint32_t row1 = min(m0 + group + 8, m - 1);
    uint32_t col = min(n0 + group, n - 1);
    uint32_t words = k / (NVFP4 ? 8 : 4);
    const uint32_t* a0 = aq + (size_t)row0 * words + sub;
    const uint32_t* a1 = aq + (size_t)row1 * words + sub;
    // Interleaved matrices contain successive 128-byte stripes of eight rows.
    // Every lane reads one consecutive word; scales still use logical rows.
    const uint32_t* b = Interleaved ? w + (size_t)n0 * words + lane
                                    : w + (size_t)col * words + sub;
    float acc[4] = {};
    for (uint32_t chunk = 0; chunk < words; chunk += 8 * Groups) {
        uint2 pairs[Groups];
        if constexpr (Groups > 1) {
            size_t tile_offset = size_t(n0 / 512 * 512) * words;
            const uint4 *stripe = reinterpret_cast<const uint4 *>(w + tile_offset + size_t(chunk) * 512);
            unsigned slot = (n0 % 512) * 4 + lane;
#pragma unroll
            for (int i = 0; i < Groups / 2; i++) {
                uint4 v = stripe[slot * (Groups / 2) + i];
                pairs[i * 2] = make_uint2(v.x, v.y);
                pairs[i * 2 + 1] = make_uint2(v.z, v.w);
            }
        }
#pragma unroll
        for (int i = 0; i < Groups; i++) {
            uint32_t j = chunk + i * 8;
            constexpr size_t stride_b = Interleaved ? 8 : 1;
            uint32_t b0, b1;
            if constexpr (Groups > 1) {
                b0 = pairs[i].x;
                b1 = pairs[i].y;
            } else if constexpr (Paired) {
                size_t tile_offset = (size_t)(n0 / 128 * 128) * words;
                const uint2 *stripe = reinterpret_cast<const uint2 *>(w + tile_offset + (size_t)j * 128);
                uint2 pair = stripe[(n0 % 128) * 4 + lane];
                b0 = pair.x;
                b1 = pair.y;
            } else {
                b0 = b[j * stride_b];
                b1 = b[(j + 4) * stride_b];
            }
            uint32_t a[4] = {a0[j], a1[j], a0[j + 4], a1[j + 4]};
            if constexpr (NVFP4) {
                uint32_t ar = (sub & 1) ? row1 : row0;
                size_t stride = k / 64; // four consecutive scale bytes per MMA
                uint32_t sa = static_cast<const uint32_t *>(as)[ar * stride + j / 8];
                uint32_t sb;
                if constexpr (TiledScales) {
                    static_assert(Groups == 4);
                    // Four consecutive MMAs share a 16-byte scale fragment.
                    const unsigned si = n0 / 512 * 512 * (k / 256) + (chunk / 32) * 512 + col % 512;
                    uint4 scales = Cached ? decode_scales(ws, si) : static_cast<const uint4 *>(ws)[si];
                    sb = i == 0 ? scales.x : i == 1 ? scales.y : i == 2 ? scales.z : scales.w;
                } else {
                    sb = static_cast<const uint32_t *>(ws)[col * stride + j / 8];
                }
                nq_mma_nvfp4(acc, a, b0, b1, sa, sb);
            } else {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
        }
    }
    float alpha = 1.f;
    if constexpr (NVFP4) alpha = (1.f / *input_global) * (1.f / *weight_global);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t r = m0 + group + (i / 2) * 8;
        uint32_t c = n0 + sub * 2 + i % 2;
        if (r >= m || c >= n) continue;
        float val = acc[i];
        if constexpr (NVFP4) {
            val *= alpha;
        } else {
            val *= __bfloat162float(static_cast<const __nv_bfloat16*>(ws)[c]);
            val *= static_cast<const float*>(as)[r];
        }
        __nv_bfloat16 rounded = __float2bfloat16_rn(val);
        size_t index = (size_t)r * n + c;
        if (wide) static_cast<float*>(out)[index] = __bfloat162float(rounded);
        else static_cast<__nv_bfloat16*>(out)[index] = rounded;
    }
}

extern "C" __global__ void qwen35_project_fp8(
    const uint32_t* aq, const uint32_t* w, const float* as, const __nv_bfloat16* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide
) {
    projection<false>(aq, w, as, ws, nullptr, nullptr, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_nvfp4(
    const uint32_t* aq, const uint32_t* w, const uint8_t* as, const uint8_t* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide,
    const float* input_global, const float* weight_global
) {
    projection<true>(aq, w, as, ws, input_global, weight_global, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_fp8_interleaved(
    const uint32_t* aq, const uint32_t* w, const float* as, const __nv_bfloat16* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide
) {
    // At decode all MMA input rows refer to the same token. A literal row
    // count lets the compiler reuse its loads and simplify the output stores.
    if (m == 1)
        projection<false, true>(aq, w, as, ws, nullptr, nullptr, 1, k, n, out, wide);
    else
        projection<false, true>(aq, w, as, ws, nullptr, nullptr, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_nvfp4_interleaved(
    const uint32_t* aq, const uint32_t* w, const uint8_t* as, const uint8_t* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide,
    const float* input_global, const float* weight_global
) {
    if (m == 1)
        projection<true, true>(aq, w, as, ws, input_global, weight_global, 1, k, n, out, wide);
    else
        projection<true, true>(aq, w, as, ws, input_global, weight_global, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_fp8_paired(
    const uint32_t* aq, const uint32_t* w, const float* as, const __nv_bfloat16* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide
) {
    if (m == 1)
        projection<false, true, true>(aq, w, as, ws, nullptr, nullptr, 1, k, n, out, wide);
    else
        projection<false, true, true>(aq, w, as, ws, nullptr, nullptr, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_nvfp4_paired(
    const uint32_t* aq, const uint32_t* w, const uint8_t* as, const uint8_t* ws,
    uint32_t m, uint32_t k, uint32_t n, void* out, int wide,
    const float* input_global, const float* weight_global
) {
    if (m == 1)
        projection<true, true, true>(aq, w, as, ws, input_global, weight_global, 1, k, n, out, wide);
    else
        projection<true, true, true>(aq, w, as, ws, input_global, weight_global, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_fp8_wide(const uint32_t *aq, const uint32_t *w, const float *as,
                                                   const __nv_bfloat16 *ws, uint32_t m, uint32_t k,
                                                   uint32_t n, void *out, int wide) {
    if (m == 1)
        projection<false, true, true, 2>(aq, w, as, ws, nullptr, nullptr, 1, k, n, out, wide);
    else
        projection<false, true, true, 2>(aq, w, as, ws, nullptr, nullptr, m, k, n, out, wide);
}

// Each warp streams eight channels. For SoloSpec both 16-row token tiles
// consume the same weight stripe. At 7/8 rows duplicate the activation
// in the unused half of the MMA instead of loading a second row.
template<int Tiles, int Unroll>
__device__ void fp8_decode(
    const uint32_t *__restrict__ aq, const uint4 *__restrict__ w, const float *__restrict__ as,
    const __nv_bfloat16 *__restrict__ ws, uint32_t m, uint32_t k, uint32_t n, void *out, int wide,
    uint32_t first_block = 0) {
    const int lane = threadIdx.x % 32, group = lane / 4, sub = lane % 4;
    const uint32_t channel = ((blockIdx.x - first_block) * (blockDim.x / 32) + threadIdx.x / 32) * 8;
    w += size_t(channel / 512 * 512) * (k / 16) + channel % 512 * 4 + lane;
    float c[Tiles][4] = {};
    for (uint32_t first = 0; first < k / 64; first += Unroll) {
        uint4 weights[Unroll];
#pragma unroll
        for (int i = 0; i < Unroll; ++i) {
            uint4 &b = weights[i];
            asm volatile("ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                         : "l"(w + size_t(first + i) * 2048));
        }
#pragma unroll
        for (int i = 0; i < Unroll; ++i) {
            const uint4 b = weights[i];
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                uint32_t row = t * 16 + group;
                const auto *a0 = aq + size_t(Tiles == 1 ? min(row, m - 1) : row) * (k / 4) + sub;
                const auto *a1 = Tiles == 1 ? a0 : aq + size_t(min(row + 8, m - 1)) * (k / 4) + sub;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t word = (first + i) * 16 + j * 8;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(c[t][0]), "+f"(c[t][1]), "+f"(c[t][2]), "+f"(c[t][3])
                                 : "r"(a0[word]), "r"(a1[word]), "r"(a0[word + 4]), "r"(a1[word + 4]),
                                   "r"(j ? b.z : b.x), "r"(j ? b.w : b.y));
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 2 * Tiles; ++i) {
            uint32_t row = t * 16 + group + (i / 2) * 8;
            if (row >= m) continue;
            uint32_t col = channel + sub * 2 + i % 2;
            auto value = __float2bfloat16_rn(c[t][i] * __bfloat162float(ws[col]) * as[row]);
            size_t index = size_t(row) * n + col;
            if (wide) static_cast<float *>(out)[index] = __bfloat162float(value);
            else static_cast<__nv_bfloat16 *>(out)[index] = value;
        }
    }
}

extern "C" __global__ void qwen35_project_fp8_decode(
    const uint32_t *aq, const uint4 *w, const float *as, const __nv_bfloat16 *ws,
    uint32_t m, uint32_t k, uint32_t n, void *out, int wide) {
    fp8_decode<1, 8>(aq, w, as, ws, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_fp8_block(
    const uint32_t *aq, const uint4 *w, const float *as, const __nv_bfloat16 *ws,
    uint32_t m, uint32_t k, uint32_t n, void *out, int wide) {
    fp8_decode<2, 4>(aq, w, as, ws, m, k, n, out, wide);
}

#include "qwen35_fp8_cache.cuh"

extern "C" __global__ void qwen35_cached_qkv(
    const uint32_t *aq, const float *as,
    const fp8_cache::Tile *q, const __nv_bfloat16 *qs,
    const fp8_cache::Tile *k, const __nv_bfloat16 *ks,
    const fp8_cache::Tile *v, const __nv_bfloat16 *vs, __nv_bfloat16 *out) {
    const unsigned block = blockIdx.x;
    const bool query = block < 12288/8, key = block < 13312/8;
    const unsigned start = query ? 0 : key ? 12288 : 13312;
    fp8_cache::project(aq, query ? q : key ? k : v, as, query ? qs : key ? ks : vs,
                       block - start/8, out + start, 0);
}

// Each block owns 32 channels of one matrix. Keep the three original
// [tokens, channels] outputs, including their separate row strides.
extern "C" __global__ void qwen35_project_fp8_qkv(
    const uint32_t *aq, const float *as,
    const uint32_t *q, const __nv_bfloat16 *qs, const uint32_t *k, const __nv_bfloat16 *ks,
    const uint32_t *v, const __nv_bfloat16 *vs, uint32_t rows, __nv_bfloat16 *out) {
    const uint32_t block = rows == 1 ? blockIdx.y : blockIdx.x;
    const bool query = block < 12288 / 32;
    const bool key = block < (12288 + 1024) / 32;
    const uint32_t start = query ? 0 : key ? 12288 : 13312;
    const uint32_t width = query ? 12288 : 1024;
    const auto *weight = query ? q : key ? k : v;
    const auto *scale = query ? qs : key ? ks : vs;
    out += rows * start;
    if (rows == 1)
        projection<false, true, true, 2>(aq, weight, as, scale, nullptr, nullptr,
                                         1, 5120, width, out, 0, start / 32);
    else
        fp8_decode<2, 4>(aq, reinterpret_cast<const uint4 *>(weight), as, scale,
                         32, 5120, width, out, 0, start / 32);
}

// Two K=32 MMAs per 64-byte stripe. The B tile keeps the on-device
// (channel/8, lane, fragment) layout; A is swizzled for ldmatrix.x4.
struct Fp8PrefillStage {
    uint4 a[128][4];
    uint4 b[128 * 4];
};

__device__ __forceinline__ void fp8_stage(Fp8PrefillStage &stage, const CUtensorMap *map,
                                          const uint4 *w, uint32_t first_row, int stripe, uint64_t *barrier) {
    if (threadIdx.x == 0) {
        const unsigned bar = __cvta_generic_to_shared(barrier);
        // A tensor-map load swizzles the activation tile for ldmatrix; the
        // packed weights already form one contiguous 8 KiB tile. Both issue
        // against the same 16 KiB transaction barrier.
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;"
                     "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%1], [%2, {%3,%4}], [%0];"
                     "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], 8192, [%0];"
                     :: "r"(bar), "r"((unsigned)__cvta_generic_to_shared(stage.a)), "l"(map),
                        "r"(stripe * 64), "r"(first_row), "r"((unsigned)__cvta_generic_to_shared(stage.b)),
                        "l"(w + stripe * (512 * 4)) : "memory");
    }
}

extern "C" __global__ __launch_bounds__(256) void qwen35_project_fp8_prefill(
    const __grid_constant__ CUtensorMap aq, const uint4 *__restrict__ w, const float *__restrict__ as,
    const __nv_bfloat16 *__restrict__ ws, uint32_t m, uint32_t k, uint32_t n, void *out, int wide) {
    union TileStorage {
        Fp8PrefillStage stages[3];
        uint4 output[128][16];
    };
    __shared__ __align__(512) TileStorage storage;
    extern __shared__ uint64_t barriers[];
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            unsigned bar = __cvta_generic_to_shared(barriers + i);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    auto &stages = storage.stages;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int warp_row = (warp / 4) * 64, warp_col = (warp % 4) * 32;
    const uint32_t first_row = blockIdx.x * 128, first_col = blockIdx.y * 128;
    w += size_t(first_col / 512 * 512) * (k / 16) + (first_col % 512) * 4;
    float acc[4][4][4] = {};
    fp8_stage(stages[0], &aq, w, first_row, 0, barriers);
    if (k >= 128) fp8_stage(stages[1], &aq, w, first_row, 1, barriers + 1);
    for (uint32_t stripe = 0; stripe < k / 64; ++stripe) {
        if (threadIdx.x == 0) {
            unsigned bar = __cvta_generic_to_shared(barriers + stripe % 3);
            // Each reuse of a stage flips its barrier phase. The following
            // CTA synchronization makes the completed tile visible to all readers.
            asm volatile("{ .reg .pred done; WAIT_FP8: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;"
                         "@!done bra WAIT_FP8; }" :: "r"(bar), "r"((stripe / 3) & 1) : "memory");
        }
        __syncthreads(); // finish reads before issuing copies into a recycled stage
        if (stripe + 2 < k / 64)
            fp8_stage(stages[(stripe + 2) % 3], &aq, w, first_row, stripe + 2, barriers + (stripe + 2) % 3);
        const auto &s = stages[stripe % 3];
        uint4 b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) b[j] = s.b[(warp_col + j * 8) * 4 + lane];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = warp_row + i * 16 + (lane % 16);
                int segment = (2 * half + lane / 16) ^ ((row / 2) % 4);
                uint4 a;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                             : "r"((unsigned)__cvta_generic_to_shared(&s.a[row][segment])) : "memory");
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float *c = acc[i][j];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
                                   "r"(half ? b[j].z : b[j].x), "r"(half ? b[j].w : b[j].y));
                }
            }
        }
    }
    // Recycle the operand buffers for coalesced stores of a full BF16 tile.
    // XOR whole 16-byte vectors so simultaneous writes to eight different
    // output rows do not all target the same shared-memory banks.
    // TMA zero-fills missing activations, but the scale and output arrays
    // have only m rows. Use the bounds-checked epilogue for a partial tile.
    if (first_row + 128 <= m && !wide && (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int r = warp_row + i * 16 + lane / 4 + h * 8;
                float token_scale = as[first_row + r];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c = warp_col + j * 8 + (lane % 4) * 2;
                    __nv_bfloat162 v = __floats2bfloat162_rn(
                        acc[i][j][h * 2] * __bfloat162float(ws[first_col + c]) * token_scale,
                        acc[i][j][h * 2 + 1] * __bfloat162float(ws[first_col + c + 1]) * token_scale);
                    auto *dst = reinterpret_cast<__nv_bfloat162 *>(&storage.output[r][c / 8 ^ (r % 8)]);
                    dst[lane % 4] = v;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = threadIdx.x / 16; r < 128; r += 16) {
            const int v = threadIdx.x % 16;
            auto *dst = static_cast<uint4 *>(out) + (size_t(first_row + r) * n + first_col) / 8;
            dst[v] = storage.output[r][v ^ (r % 8)];
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                uint32_t r = first_row + warp_row + i * 16 + lane / 4 + (d / 2) * 8;
                if (r >= m) continue;
                uint32_t c = first_col + warp_col + j * 8 + (lane % 4) * 2 + d % 2;
                __nv_bfloat16 v = __float2bfloat16_rn(acc[i][j][d] * __bfloat162float(ws[c]) * as[r]);
                size_t index = size_t(r) * n + c;
                if (wide) static_cast<float *>(out)[index] = __bfloat162float(v);
                else static_cast<__nv_bfloat16 *>(out)[index] = v;
            }
        }
    }
}

extern "C" __global__ void qwen35_project_nvfp4_wide(const uint32_t *aq, const uint32_t *w, const uint8_t *as,
                                                     const uint8_t *ws, uint32_t m, uint32_t k, uint32_t n,
                                                     void *out, int wide, const float *input_global,
                                                     const float *weight_global) {
    if (m == 1)
        projection<true, true, true, 4>(aq, w, as, ws, input_global, weight_global, 1, k, n, out, wide);
    else
        projection<true, true, true, 4>(aq, w, as, ws, input_global, weight_global, m, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_nvfp4_cached(
    const uint32_t *aq, const uint32_t *w, const uint8_t *as, const uint8_t *ws, uint32_t m,
    uint32_t k, uint32_t n, void *out, int wide, const float *input_global, const float *weight_global) {
    projection<true, true, true, 4, true, true>(aq, w, as, ws, input_global, weight_global, 1, k, n, out, wide);
}

extern "C" __global__ void qwen35_project_nvfp4_tiled_scales(
    const uint32_t *aq, const uint32_t *w, const uint8_t *as, const uint8_t *ws, uint32_t m,
    uint32_t k, uint32_t n, void *out, int wide, const float *input_global, const float *weight_global) {
    if (m == 1)
        projection<true, true, true, 4, true>(aq, w, as, ws, input_global, weight_global, 1, k, n, out, wide);
    else
        projection<true, true, true, 4, true>(aq, w, as, ws, input_global, weight_global, m, k, n, out, wide);
}

// One byte base and eight bytes of unsigned offsets for the sixteen E4M3
// codes in a row fragment. Keep the two planes contiguous across channels.
// 0xff always selects the original prefill fragment, including for all-0xff.
struct MlpScales {
    static constexpr int count = 5120 * 17408 / 256;
    uint2 offsets[count];
    uint8_t base[count];
};
static_assert(sizeof(MlpScales) == 9 * MlpScales::count);

extern "C" __global__ void qwen35_pack_mlp_scales(const uint4 *src, MlpScales *dst) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 v = src[i];
    const auto *bytes = reinterpret_cast<const unsigned char *>(&v);
    unsigned lo = 255, hi = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        lo = min(lo, unsigned(bytes[j]));
        hi = max(hi, unsigned(bytes[j]));
    }
    // No borrow between bytes: lo is the minimum over the whole fragment.
    unsigned bias = lo * 0x01010101u;
    dst->offsets[i] = {(v.x - bias) | ((v.y - bias) << 4),
                       (v.z - bias) | ((v.w - bias) << 4)};
    dst->base[i] = hi - lo <= 15 ? lo : 255;
}

__device__ __forceinline__ uint4 mlp_scales(const MlpScales *s, const uint4 *raw, int i) {
    const uint2 v = s->offsets[i];
    const unsigned base = s->base[i];
    if (base == 255) return raw[i];
    const unsigned b = base * 0x01010101u, mask = 0x0f0f0f0fu;
    return {(v.x & mask) + b, ((v.x >> 4) & mask) + b,
            (v.y & mask) + b, ((v.y >> 4) & mask) + b};
}

template<bool Streaming>
__device__ __forceinline__ void load_gate_up_stripe(const uint4 *p, uint4 (&v)[2]);

// Native SM121 block-scaled MMA. A packed 128-byte stripe holds four
// successive K=64 fragments, with all four scale words in one aligned load.
// In the gate/up prefill variant, two token tiles share each weight fragment.
template<int K, int N, int Rows, int TokenTiles, int Warps, int Unroll>
__device__ void nvfp4_mlp_tile(
    const uint32_t *__restrict__ aq, const uint32_t *__restrict__ packed,
    const uint32_t *__restrict__ activation_scales, const uint32_t *__restrict__ weight_scales,
    __nv_bfloat16 *out, const float *input_global, const float *weight_global,
    const MlpScales *compact = nullptr) {
    constexpr int words = K / 8, scale_words = K / 64;
    const int lane = threadIdx.x % 32, group = lane / 4, sub = lane % 4;
    const int first_row = blockIdx.x * (16 * TokenTiles);
    const int channel = (blockIdx.y * Warps + threadIdx.x / 32) * 8;
    const int tile = channel / 512 * 512, within = channel % 512;
    const auto *weights = reinterpret_cast<const uint4 *>(packed + tile * words) + (within * 4 + lane) * 2;
    const auto *scales = reinterpret_cast<const uint4 *>(weight_scales);
    const int scale_base = tile * (K / 256) + within + group;
    float acc[TokenTiles][4] = {};
#pragma unroll Unroll
    for (int stripe = 0; stripe < scale_words / 4; ++stripe) {
        uint4 b[2];
        load_gate_up_stripe<Rows == 1>(weights + stripe * (512 * 8), b);
        const int si = scale_base + stripe * 512;
        const uint4 sb = Rows == 1 ? mlp_scales(compact, scales, si) : scales[si];
#pragma unroll
        for (int t = 0; t < TokenTiles; ++t) {
            const int row = Rows == 1 ? 0 : first_row + 16 * t + group, row1 = min(row + 8, Rows - 1);
            const auto *sa_row = activation_scales + ((sub & 1) ? row1 : row) * scale_words;
            const uint4 sa = reinterpret_cast<const uint4 *>(sa_row)[stripe];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int word = stripe * 32 + j * 8 + sub;
                const uint32_t a[4] = {aq[row * words + word], aq[row1 * words + word],
                                       aq[row * words + word + 4], aq[row1 * words + word + 4]};
                const uint4 pair = b[j / 2];
                nq_mma_nvfp4(acc[t], a, (j & 1) ? pair.z : pair.x, (j & 1) ? pair.w : pair.y,
                             j == 0 ? sa.x : j == 1 ? sa.y : j == 2 ? sa.z : sa.w,
                             j == 0 ? sb.x : j == 1 ? sb.y : j == 2 ? sb.z : sb.w);
            }
        }
    }
    const float alpha = (1.f / *input_global) * (1.f / *weight_global);
#pragma unroll
    for (int t = 0; t < TokenTiles; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = first_row + t * 16 + group + (i / 2) * 8;
            if (r < Rows) out[r * N + channel + sub * 2 + i % 2] = __float2bfloat16_rn(acc[t][i] * alpha);
        }
    }
}

extern "C" __global__ void qwen35_decode_down(
    const uint32_t *aq, const uint32_t *w, const uint32_t *as, const uint32_t *ws,
    __nv_bfloat16 *out, const float *ig, const float *wg, const MlpScales *compact) {
    nvfp4_mlp_tile<17408, 5120, 1, 1, 4, 4>(aq, w, as, ws, out, ig, wg, compact);
}

extern "C" __global__ void qwen35_project_nvfp4_mlp(
    const uint32_t *aq, const uint32_t *w, const uint32_t *as, const uint32_t *ws,
    uint32_t rows, uint32_t k, uint32_t n, __nv_bfloat16 *out, int wide,
    const float *input_global, const float *weight_global) {
    if (k == 5120)
        nvfp4_mlp_tile<5120, 17408, 64, 2, 4, 2>(aq, w, as, ws, out, input_global, weight_global);
    else if (rows == 512)
        nvfp4_mlp_tile<17408, 5120, 512, 1, 8, 4>(aq, w, as, ws, out, input_global, weight_global);
    else if (rows == 64)
        nvfp4_mlp_tile<17408, 5120, 64, 1, 8, 4>(aq, w, as, ws, out, input_global, weight_global);
    else if (rows == 32)
        nvfp4_mlp_tile<17408, 5120, 32, 2, 4, 2>(aq, w, as, ws, out, input_global, weight_global);
    else
        nvfp4_mlp_tile<17408, 5120, 8, 1, 4, 4>(aq, w, as, ws, out, input_global, weight_global);
}

__device__ __forceinline__ __nv_bfloat16 swiglu_product(__nv_bfloat16 gate, __nv_bfloat16 up) {
    float x = float(gate);
    return __float2bfloat16_rn(x / (1.f + expf(-x))) * up;
}

__device__ __forceinline__ uint32_t stripe_word(uint4 v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

template<bool Streaming>
__device__ __forceinline__ void load_gate_up_stripe(const uint4 *p, uint4 (&v)[2]) {
    if constexpr (Streaming) {
        // Decode and verifier weights are consumed once; load 32 aligned bytes per lane.
        asm("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(v[0].x), "=r"(v[0].y), "=r"(v[0].z), "=r"(v[0].w),
              "=r"(v[1].x), "=r"(v[1].y), "=r"(v[1].z), "=r"(v[1].w) : "l"(p));
    } else {
        v[0] = p[0];
        v[1] = p[1];
    }
}

enum class GateScales { Native, Cached, Compact };

template<int Rows, int Unroll, GateScales Layout = GateScales::Native>
__device__ void gate_up_tile(
    const uint32_t *aq, const uint4 *activation_scales,
    const uint4 *gate, const uint4 *up, const uint4 *gate_scales, const uint4 *up_scales,
    const float *input_global, const float *gate_global, const float *up_global,
    __nv_bfloat16 *out, const MlpScales *compact = nullptr) {
    constexpr int k = 5120, n = 17408;
    constexpr bool Verify = Rows <= 8;
    const int lane = threadIdx.x % 32, group = lane / 4, sub = lane % 4;
    const int row = Rows == 1 ? 0 : blockIdx.x * 16 + group, row1 = row + 8;
    const int channel = (blockIdx.y * blockDim.x / 32 + threadIdx.x / 32) * 8;
    const int tile = channel / 512 * 512, within = channel % 512;
    const int weight_base = tile * (k / 32) + (within * 4 + lane) * 2;
    const int scale_base = tile * (k / 256) + within + group;
    float gate_acc[4] = {}, up_acc[4] = {};
#pragma unroll Unroll
    for (int stripe = 0; stripe < k / 256; ++stripe) {
        const int wi = weight_base + stripe * 4096, si = scale_base + stripe * 512;
        uint4 gate_words[2], up_words[2];
        load_gate_up_stripe<Verify>(gate + wi, gate_words);
        load_gate_up_stripe<Verify>(up + wi, up_words);
        const auto *selected = (Verify && (sub & 1)) ? up_scales : gate_scales;
        const uint4 gs = Layout == GateScales::Cached ? decode_scales(selected, si)
                       : Layout == GateScales::Compact ? mlp_scales(compact + (sub & 1), selected, si)
                       : selected[si];
        const uint4 us = Verify ? uint4{} : up_scales[si];
        const int scale_row = (!Verify && (sub & 1)) ? row1 : row;
        const uint4 as = activation_scales[scale_row * (k / 256) + stripe];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int word = stripe * 32 + j * 8 + sub;
            const uint4 g = gate_words[j / 2], u = up_words[j / 2];
            const uint32_t g0 = (j & 1) ? g.z : g.x, g1 = (j & 1) ? g.w : g.y;
            const uint32_t u0 = (j & 1) ? u.z : u.x, u1 = (j & 1) ? u.w : u.y;
            const uint32_t a0 = aq[row * (k / 8) + word], a1 = aq[row * (k / 8) + word + 4];
            if constexpr (Verify) {
                // Transposed tile: eight gate and eight up channels are the 16
                // MMA rows, the eight tokens are columns. One MMA computes both.
                const uint32_t weights[4] = {g0, u0, g1, u1};
                nq_mma_nvfp4(gate_acc, weights, a0, a1, stripe_word(gs, j), stripe_word(as, j));
            } else {
                const uint32_t a[4] = {a0, aq[row1 * (k / 8) + word], a1, aq[row1 * (k / 8) + word + 4]};
                nq_mma_nvfp4(gate_acc, a, g0, g1, stripe_word(as, j), stripe_word(gs, j));
                nq_mma_nvfp4(up_acc, a, u0, u1, stripe_word(as, j), stripe_word(us, j));
            }
        }
    }
    const float gate_alpha = (1.f / *input_global) * (1.f / *gate_global);
    const float up_alpha = (1.f / *input_global) * (1.f / *up_global);
    // Decode broadcasts row zero to every MMA column. Store only column zero.
    if (Rows == 1 && sub != 0) return;
#pragma unroll
    for (int j = 0; j < (Rows == 1 ? 1 : Verify ? 2 : 4); ++j) {
        const int token = Verify ? sub * 2 + j : row + (j / 2) * 8;
        const int col = channel + (Verify ? group : sub * 2 + j % 2);
        const float u = Verify ? gate_acc[j + 2] : up_acc[j];
        out[token * n + col] = swiglu_product(__float2bfloat16_rn(gate_acc[j] * gate_alpha),
                                               __float2bfloat16_rn(u * up_alpha));
    }
}

extern "C" __global__ void qwen35_nvfp4_cached_gate_up(
    const uint32_t *aq, const uint4 *as, const uint4 *g, const uint4 *u,
    const uint4 *gs, const uint4 *us, const float *ig, const float *gg, const float *ug,
    uint32_t rows, __nv_bfloat16 *out) {
    gate_up_tile<1, 2, GateScales::Cached>(aq, as, g, u, gs, us, ig, gg, ug, out);
}

extern "C" __global__ void qwen35_decode_gate_up(
    const uint32_t *aq, const uint4 *as, const uint4 *g, const uint4 *u,
    const uint4 *gs, const uint4 *us, const float *ig, const float *gg, const float *ug,
    __nv_bfloat16 *out, const MlpScales *compact) {
    gate_up_tile<1, 4, GateScales::Compact>(aq, as, g, u, gs, us, ig, gg, ug, out, compact);
}

extern "C" __global__ void qwen35_nvfp4_gate_up(
    const uint32_t *aq, const uint4 *as, const uint4 *g, const uint4 *u,
    const uint4 *gs, const uint4 *us, const float *ig, const float *gg, const float *ug,
    uint32_t rows, __nv_bfloat16 *out) {
    if (rows == 1) gate_up_tile<1, 4>(aq, as, g, u, gs, us, ig, gg, ug, out);
    else if (rows == 8) gate_up_tile<8, 4>(aq, as, g, u, gs, us, ig, gg, ug, out);
    else gate_up_tile<16, 2>(aq, as, g, u, gs, us, ig, gg, ug, out);
}

template<int Fragments>
__device__ __forceinline__ void store_quantized_gate_up(
    const float (&acc)[Fragments][4][4], float alpha, float up_alpha,
    __nv_bfloat16 *out, const float *down_global, int total_rows, int first, int col) {
    constexpr int n = 17408;
    const int lane = threadIdx.x % 32;
    // A warp owns all 16 output channels for this NVFP4 scale group.
    // Preserve the two projection roundings and BF16 SwiGLU rounding.
    auto *packed = reinterpret_cast<uint8_t *>(out);
    auto *scales = packed + size_t(total_rows) * (n / 2);
    const float global = *down_global;
#pragma unroll
    for (int r = 0; r < Fragments; ++r) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float vals[2][2], peak = 0.f;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto g = __float2bfloat16_rn(acc[r][2 * c][half * 2 + j] * alpha);
                    auto u = __float2bfloat16_rn(acc[r][2 * c + 1][half * 2 + j] * up_alpha);
                    vals[c][j] = float(swiglu_product(g, u));
                    peak = fmaxf(peak, fabsf(vals[c][j]));
                }
            }
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
            const __nv_fp8_e4m3 sf(global * (peak * reciprocal_ftz(6.f)));
            const float mul = sf.__x ? reciprocal_ftz(float(sf) * reciprocal_ftz(global)) : 0.f;
            const int row = first + 16 * r + lane / 4 + half * 8;
            // All lanes must participate in the scale shuffles above.
            if (row >= total_rows) continue;
            const size_t base = size_t(row) * n + col;
            if (lane % 4 == 0) scales[base / 16] = sf.__x;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                packed[base / 2 + c * 4 + lane % 4] = __nv_cvt_float2_to_fp4x2(
                    make_float2(vals[c][0] * mul, vals[c][1] * mul), __NV_E2M1, cudaRoundNearest);
            }
        }
    }
}

// A 512-token chunk fills every tile. Four warps share a swizzled 64 x
// 256 activation stripe; each holds its weights across four token fragments.
// In the fused kernel adjacent register tiles represent gate/up of the same
// channels, so they also share the activation fragment and its block scales.
template<bool Fused, bool Quantize = false>
__device__ __forceinline__ void nvfp4_prefill_tile(
    const uint4 *aq, const uint4 *as, const uint4 *w, const uint4 *ws,
    const uint4 *up, const uint4 *us, const float *ig, const float *wg,
    const float *ug, __nv_bfloat16 *out, const float *down_global = nullptr) {
    constexpr int k = Fused ? 5120 : 17408, n = Fused ? 17408 : 5120;
    constexpr int rows = 64, columns = Fused ? 16 : 32;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int first = blockIdx.x * rows;
    const int col = (blockIdx.y * 4 + warp) * columns;
    const int tile = col / 512 * 512;
    __shared__ uint4 activ[rows][8];
    float acc[rows / 16][4][4] = {};
    for (int stripe = 0; stripe < k / 256; ++stripe) {
#pragma unroll
        for (int i = threadIdx.x; i < rows * 8; i += 128) {
            const int r = i / 8, part = i % 8;
            activ[r][part ^ (r % 8)] = aq[(first + r) * (k / 32) + stripe * 8 + part];
        }
        uint4 b[4][2], sb[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const bool upper = Fused && c % 2;
            const int within = col % 512 + (Fused ? c / 2 : c) * 8;
            const int wi = tile * (k / 32) + stripe * 4096 + (within * 4 + lane) * 2;
            const int si = tile * (k / 256) + stripe * 512 + within + lane / 4;
            load_gate_up_stripe<false>((upper ? up : w) + wi, b[c]);
            sb[c] = (upper ? us : ws)[si];
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < rows / 16; ++r) {
            const int sr = first + 16 * r + lane / 4 + (lane & 1) * 8;
            const uint4 sa = as[sr * (k / 256) + stripe];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Lanes 0..15 supply rows for the first 16 bytes; lanes
                // 16..31 supply the second half of the same MMA fragment.
                const int part = (2 * j + lane / 16) ^ (lane % 8);
                const auto addr = (uint32_t)__cvta_generic_to_shared(&activ[16 * r + lane % 16][part]);
                uint32_t a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 v = b[c][j / 2];
                    nq_mma_nvfp4(acc[r][c], a, j % 2 ? v.z : v.x, j % 2 ? v.w : v.y,
                                 stripe_word(sa, j), stripe_word(sb[c], j));
                }
            }
        }
        __syncthreads();
    }
    const float alpha = (1.f / *ig) * (1.f / *wg);
    const float up_alpha = Fused ? (1.f / *ig) * (1.f / *ug) : 0.f;
    if constexpr (Quantize) {
        store_quantized_gate_up(acc, alpha, up_alpha, out, down_global, gridDim.x * rows, first, col);
    } else {
#pragma unroll
        for (int r = 0; r < rows / 16; ++r) {
#pragma unroll
            for (int c = 0; c < columns / 8; ++c) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row = first + 16 * r + lane / 4 + (j / 2) * 8;
                    const int channel = col + c * 8 + lane % 4 * 2 + j % 2;
                    __nv_bfloat16 value = __float2bfloat16_rn(acc[r][Fused ? 2 * c : c][j] * alpha);
                    if constexpr (Fused)
                        value = swiglu_product(value, __float2bfloat16_rn(acc[r][2 * c + 1][j] * up_alpha));
                    out[row * n + channel] = value;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void qwen35_nvfp4_gate_up_prefill(
    const uint4 *aq, const uint4 *as, const uint4 *g, const uint4 *u,
    const uint4 *gs, const uint4 *us, const float *ig, const float *gg, const float *ug,
    uint32_t rows, __nv_bfloat16 *out) {
    nvfp4_prefill_tile<true>(aq, as, g, gs, u, us, ig, gg, ug, out);
}

extern "C" __global__ __launch_bounds__(128) void qwen35_nvfp4_down_prefill(
    const uint4 *aq, const uint4 *w, const uint4 *as, const uint4 *ws,
    uint32_t rows, uint32_t k, uint32_t n, __nv_bfloat16 *out, int wide,
    const float *ig, const float *wg) {
    nvfp4_prefill_tile<false>(aq, as, w, ws, nullptr, nullptr, ig, wg, nullptr, out);
}

extern "C" __global__ __launch_bounds__(128) void qwen35_nvfp4_gate_up_quantized(
    const uint4 *aq, const uint4 *as, const uint4 *g, const uint4 *u,
    const uint4 *gs, const uint4 *us, const float *ig, const float *gg, const float *ug,
    uint32_t rows, __nv_bfloat16 *out, const float *down_global) {
    nvfp4_prefill_tile<true, true>(aq, as, g, gs, u, us, ig, gg, ug, out, down_global);
}

#include "qwen35_nvfp4_tma.cuh"

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// One CTA per token/head. A text token's interleaved T/H/W RoPE positions
// are identical. Pair (i, i+32) only; [64,256) bypasses rotation.
extern "C" __global__ void qwen35_prepare_qkv(
    const __nv_bfloat16* q_gate, const __nv_bfloat16* key, const __nv_bfloat16* value,
    const __nv_bfloat16* qw, const __nv_bfloat16* kw,
    const __nv_bfloat16* k_scale, const __nv_bfloat16* v_scale,
    uint32_t position, float eps, float theta,
    uint8_t* k_cache, uint8_t* v_cache, __nv_bfloat16* query, const int* paths
) {
    bool is_k = !q_gate || blockIdx.y >= 24;
    int head = q_gate && is_k ? blockIdx.y - 24 : blockIdx.y;
    int t = threadIdx.x;
    size_t row = blockIdx.x;
    size_t kv_row = (row * 4 + head) * 256;
    const __nv_bfloat16* x = is_k ? key + kv_row : q_gate + (row * 24 + head) * 512;
    const __nv_bfloat16* weight = is_k ? kw : qw;
    float a = float(x[t]), b = float(x[t + 128]);
    float even = float(x[2 * t]), odd = float(x[2 * t + 1]);
    float sum = warp_sum(fmaf(even, even, odd * odd));
    __shared__ float sums[4], norm[64];
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    float inv = rsqrtf(((sums[0] + sums[2]) + (sums[1] + sums[3])) / 256.f + eps);
    a = float(__float2bfloat16_rn((a * inv) * (1.f + float(weight[t]))));
    b = float(__float2bfloat16_rn((b * inv) * (1.f + float(weight[t + 128]))));
    // Both the normalized vectors and the vLLM sin/cos cache are BF16.
    if (t < 64) norm[t] = a;
    __syncthreads();
    if (t < 64) {
        float freq = 1.f / powf(theta, float(t % 32) / 32.f);
        float s, c;
        size_t depth = paths ? paths[row * 33] : row;
        sincosf(float(position + depth) * freq, &s, &c);
        s = float(__float2bfloat16_rn(s));
        c = float(__float2bfloat16_rn(c));
        a = float(__float2bfloat16_rn(a * c + (t < 32 ? -s : s) * norm[t ^ 32]));
    }
    if (is_k) {
        size_t dst = size_t(position) * 1024 + kv_row + t;
        float ks = float(*k_scale), vs = float(*v_scale);
        k_cache[dst] = __nv_fp8_e4m3(a / ks).__x;
        k_cache[dst + 128] = __nv_fp8_e4m3(b / ks).__x;
        v_cache[dst] = __nv_fp8_e4m3(float(value[kv_row + t]) / vs).__x;
        v_cache[dst + 128] = __nv_fp8_e4m3(float(value[kv_row + t + 128]) / vs).__x;
    } else {
        size_t dst = (row * 24 + head) * 256 + t;
        query[dst] = __float2bfloat16_rn(a);
        query[dst + 128] = __float2bfloat16_rn(b);
    }
}

// Each warp evaluates eight columns; all sixteen MMA rows carry the same
// query. Probabilities and V use the same instruction for the weighted sum.
__device__ __forceinline__ void q35_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0,
                                        uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t kv_pair(const __nv_fp8_e4m3* p, int stride) {
    return __bfloat16_as_ushort(__float2bfloat16(float(p[0]))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16(float(p[stride])))) << 16);
}

// The verifier stores nodes in proposal order but must reduce K/V in
// absolute causal order, including across 32/64-key tile boundaries.
__device__ __forceinline__ size_t solo_row(size_t pos, size_t prefix, const int* path) {
    return path && pos >= prefix ? prefix + path[1 + pos - prefix] : pos;
}

__device__ void attention_short(const __nv_bfloat16* query, const __nv_fp8_e4m3* keys,
                                const __nv_fp8_e4m3* values, size_t visible, float scale,
                                float* out, size_t prefix = 0, const int* path = nullptr) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int pair = (lane % 4) * 2, key = warp * 8 + lane / 4;
    constexpr int stride = 4 * 256;
    __shared__ float logits[64];
    __shared__ __align__(4) __nv_bfloat16 prob[64];
    float accum[4][4] = {};
    float running_max = -INFINITY, denom = 0.f;
    for (size_t start = 0; start < visible; start += 64) {
        int count = min(size_t(64), visible - start);
        float scores[4] = {};
        for (int k = 0; k < 256; k += 16) {
            const uint32_t* qa = reinterpret_cast<const uint32_t*>(query + k + pair);
            uint32_t b0 = 0, b1 = 0;
            if (key < count) {
                const auto* kb = keys + solo_row(start + key, prefix, path) * stride + k + pair;
                b0 = kv_pair(kb, 1);
                b1 = kv_pair(kb + 8, 1);
            }
            q35_mma(scores, qa[0], qa[4], b0, b1);
        }
        if (lane < 4) {
            int col = warp * 8 + pair;
            logits[col] = col < count ? scores[0] * scale : -INFINITY;
            logits[col + 1] = col + 1 < count ? scores[1] * scale : -INFINITY;
        }
        __syncthreads();
        float mx = fmaxf(logits[lane], logits[lane + 32]);
        for (int d = 16; d; d /= 2)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
        if (threadIdx.x < 64) {
            constexpr float log2e = 1.4426950408889634f;
            prob[threadIdx.x] =
                threadIdx.x < count
                    ? __float2bfloat16_rn(exp2f(fmaf(logits[threadIdx.x], log2e, -(mx * log2e))))
                    : __float2bfloat16(0.f);
        }
        __syncthreads();
        float updated_max = fmaxf(running_max, mx);
        float old_scale = expf(running_max - updated_max);
        float tile_scale = expf(mx - updated_max);
        float sum[4] = {};
        for (int k = 0; k < count; k += 16) {
            const uint32_t* pa = reinterpret_cast<const uint32_t*>(prob + k + pair);
            q35_mma(sum, pa[0], pa[4], 0x3f803f80, 0x3f803f80);
        }
        denom = __fmul_rn(denom, old_scale) + __fmul_rn(sum[0], tile_scale);
        running_max = updated_max;
        __syncthreads();
        // The denominator incorporates the FP32 tile scale. P*V consumes
        // probabilities rescaled in BF16 before they enter the next MMA.
        if (threadIdx.x < 64 && tile_scale != 1.f)
            prob[threadIdx.x] = __hmul(prob[threadIdx.x], __float2bfloat16_rn(tile_scale));
        __syncthreads();
        for (int tile = 0; tile < 4; ++tile) {
            int channel = tile * 64 + warp * 8 + lane / 4;
            for (float& x : accum[tile])
                x *= old_scale;
            for (int k = 0; k < count; k += 16) {
                const uint32_t* pa = reinterpret_cast<const uint32_t*>(prob + k + pair);
                uint32_t b[2] = {};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int row = k + pair + j * 8;
                    if (path && row < count) {
                        auto at = [&](int r) {
                            return uint32_t(__bfloat16_as_ushort(__float2bfloat16(
                                float(values[solo_row(start + r, prefix, path) * stride + channel]))));
                        };
                        b[j] = at(row) | (row + 1 < count ? at(row + 1) << 16 : 0u);
                    } else if (row + 1 < count)
                        b[j] = kv_pair(values + (start + row) * stride + channel, stride);
                    else if (row < count)
                        b[j] = __bfloat16_as_ushort(
                            __float2bfloat16(float(values[(start + row) * stride + channel])));
                }
                q35_mma(accum[tile], pa[0], pa[4], b[0], b[1]);
            }
        }
        __syncthreads();
    }
    for (int tile = 0; tile < 4; ++tile) {
        if (lane < 4) {
            int col = tile * 64 + warp * 8 + pair;
            out[col] = accum[tile][0];
            out[col + 1] = accum[tile][1];
        }
    }
    if (threadIdx.x == 0) {
        out[256] = running_max;
        out[257] = denom;
    }
}

// Group consecutive query heads from the same token and KV head; their
// partition boundaries and causal masks coincide. Only KV fetch and unpack
// are shared: every per-head dot, rowsum and numerator keeps its original order.
template <int Heads, int Warps = 8>
__device__ void attention_long(const __nv_bfloat16* query, const __nv_fp8x4_e4m3* keys,
                               const __nv_fp8x4_e4m3* values, const __nv_bfloat16* k_scale,
                               size_t visible, int head, int split, int splits, float* partials) {
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const size_t query_head = size_t(blockIdx.x) * 24 + head;
    static_assert(Warps == 8 || Warps == 16);
    constexpr int channels = 64 / Warps;
    const int value_half = Warps == 8 ? 0 : warp / 8;
    const int value_warp = Warps == 8 ? warp : warp % 8;
    float qreg[Heads][8], acc[Heads][channels] = {};
    float max_score = -INFINITY, denom = 0.f;
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const auto* q = query + (query_head + h) * 256 + lane * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) qreg[h][i] = float(q[(i / 4) * 128 + i % 4]);
    }
    float scale = float(*k_scale) * (1.f / 16.f); // 1/sqrt(head_dim)
    __shared__ float scores[Heads][64], weights[Heads][64], old_scale[Heads], numerators[8][256];
    size_t tiles = (visible + 63) / 64;
    size_t tiles_per_split = (tiles + 3) / 4;
    size_t end = min(visible, (split + 1) * tiles_per_split * 64);
    for (size_t stripe = split * tiles_per_split * 64; stripe < end; stripe += 64) {
        // Only the final incomplete stripe needs bounds checks inside the unrolled loops.
        auto accumulate = [&](auto full) {
#pragma unroll
            for (int i = warp; i < 64; i += Warps) {
                bool valid = decltype(full)::value || stripe + i < visible;
                float dot[Heads] = {};
                if (valid) {
                    size_t idx = ((stripe + i) * 4 + head / 6) * 64 + lane;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float4 k = float4(keys[idx + j * 32]);
#pragma unroll
                        for (int h = 0; h < Heads; ++h)
                            dot[h] += qreg[h][j * 4] * k.x + qreg[h][j * 4 + 1] * k.y +
                                      qreg[h][j * 4 + 2] * k.z + qreg[h][j * 4 + 3] * k.w;
                    }
                }
#pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    float score = valid ? warp_sum(dot[h]) * scale : -INFINITY;
                    if (lane == 0) scores[h][i] = score;
                }
            }
            __syncthreads();
            // Each warp normalizes one whole query head. All value warps
            // consume those same rounded weights and the same rescale.
            if (warp < Heads) {
                float s0 = scores[warp][lane], s1 = scores[warp][lane + 32];
                float m = fmaxf(max_score, fmaxf(s0, s1));
                for (int d = 16; d; d >>= 1)
                    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
                float old = __expf(max_score - m);
                float p0 = float(__float2bfloat16_rn(__expf(s0 - m)));
                float p1 = float(__float2bfloat16_rn(__expf(s1 - m)));
                weights[warp][lane] = p0;
                weights[warp][lane + 32] = p1;
                if (lane == 0) old_scale[warp] = old;
                denom = denom * old + warp_sum(p0 + p1);
                max_score = m;
            }
            __syncthreads();
            float tile[Heads][channels] = {};
#pragma unroll
            for (int i = value_warp; i < 64 && (decltype(full)::value || stripe + i < visible); i += 8) {
                size_t idx = ((stripe + i) * 4 + head / 6) * 64 + lane + value_half * 32;
#pragma unroll
                for (int j = 0; j < channels / 4; ++j) {
                    float4 v = float4(values[idx + j * 32]);
#pragma unroll
                    for (int h = 0; h < Heads; ++h) {
                        float weight = weights[h][i];
                        tile[h][j * 4] += weight * v.x;
                        tile[h][j * 4 + 1] += weight * v.y;
                        tile[h][j * 4 + 2] += weight * v.z;
                        tile[h][j * 4 + 3] += weight * v.w;
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < Heads; ++h)
#pragma unroll
                for (int i = 0; i < channels; ++i)
                    acc[h][i] = acc[h][i] * old_scale[h] + tile[h][i];
        };
        if (stripe + 64 <= visible)
            accumulate(std::true_type{});
        else
            accumulate(std::false_type{});
    }
    if (warp < Heads && lane == 0) {
        float* out = partials + ((query_head + warp) * splits + split) * 258;
        out[256] = max_score;
        out[257] = denom;
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
#pragma unroll
        for (int i = 0; i < channels; ++i)
            numerators[value_warp][(i / 4 + value_half) * 128 + lane * 4 + i % 4] = acc[h][i];
        __syncthreads();
        float* out = partials + ((query_head + h) * splits + split) * 258;
        if (Warps == 8 || t < 256) {
            float num = 0.f;
            for (int w = 0; w < 8; ++w) num += numerators[w][t];
            out[t] = num;
        }
        __syncthreads();
    }
}

extern "C" __global__ void qwen35_attend(const __nv_bfloat16* query, const __nv_fp8x4_e4m3* keys,
                                         const __nv_fp8x4_e4m3* values,
                                         const __nv_bfloat16* k_scale, const __nv_bfloat16* v_scale,
                                         uint32_t position, uint32_t splits, float* partials) {
    int t = threadIdx.x;
    int head = blockIdx.y / splits, split = blockIdx.y % splits;
    size_t query_head = size_t(blockIdx.x) * 24 + head;
    size_t visible = size_t(position) + blockIdx.x + 1;
    if (visible > 256) {
        attention_long<1>(query, keys, values, k_scale, visible, head, split, splits, partials);
        return;
    }
    float* out = partials + (query_head * splits + split) * 258;
    if (split != 0) {
        out[t] = 0.f;
        if (t == 0) {
            out[256] = -INFINITY;
            out[257] = 0.f;
        }
        return;
    }
    size_t index = (head / 6) * 256;
    // XQA carries a shared KV scale and the Q:V ratio. The two FP32
    // operations are observable at BF16 softmax rounding boundaries.
    float vs = float(*v_scale);
    float qk_scale = (__fdiv_rn(float(*k_scale), vs) * vs) / 16.f;
    attention_short(
        query + query_head * 256, reinterpret_cast<const __nv_fp8_e4m3*>(keys) + index,
        reinterpret_cast<const __nv_fp8_e4m3*>(values) + index, visible, qk_scale, out);
}

extern "C" __global__ void qwen35_attend_grouped(
    const __nv_bfloat16* query, const __nv_fp8x4_e4m3* keys, const __nv_fp8x4_e4m3* values,
    const __nv_bfloat16* k_scale, uint32_t position, float* partials
) {
    attention_long<3>(query, keys, values, k_scale, size_t(position) + blockIdx.x + 1,
                      (blockIdx.y / 4) * 3, blockIdx.y % 4, 4, partials);
}

// A single query row has only 96 partitions. Give each partition more
// warps for QK and split each value warp over two 128-channel halves.
extern "C" __global__ void qwen35_attend_single(
    const __nv_bfloat16* query, const __nv_fp8x4_e4m3* keys, const __nv_fp8x4_e4m3* values,
    const __nv_bfloat16* k_scale, uint32_t position, float* partials
) {
    attention_long<1, 16>(query, keys, values, k_scale, size_t(position) + 1,
                          blockIdx.y / 4, blockIdx.y % 4, 4, partials);
}

#include "qwen35_flash.cuh"

template <bool Packed>
__device__ __forceinline__ void merge_gate(
    const float* partials, uint32_t splits, const __nv_bfloat16* v_scale,
    const __nv_bfloat16* q_gate, __nv_bfloat16* out, unsigned kv = 0
) {
    size_t head = size_t(blockIdx.x) * 24 + blockIdx.y + kv * 6;
    size_t slot = Packed ? size_t(blockIdx.x) * 6 + blockIdx.y : head;
    const float* part = partials + slot * splits * 258;
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, part[s * 258 + 256]);
    float num = 0.f, denom = 0.f;
    for (int s = 0; s < splits; ++s, part += 258) {
        float f = __expf(part[256] - m);
        num += part[threadIdx.x] * f;
        denom += part[257] * f;
    }
    __nv_bfloat16 attention = __float2bfloat16_rn(num * (__frcp_rn(denom) * float(*v_scale)));
    float gate = float(q_gate[head * 512 + 256 + threadIdx.x]);
    __nv_bfloat16 sigmoid = __float2bfloat16_rn(1.f / (1.f + expf(-gate)));
    out[head * 256 + threadIdx.x] = __hmul(attention, sigmoid);
}

extern "C" __global__ void qwen35_merge_gate(const float* partials, uint32_t splits,
    const __nv_bfloat16* v_scale, const __nv_bfloat16* q_gate, __nv_bfloat16* out) {
    merge_gate<false>(partials, splits, v_scale, q_gate, out);
}

extern "C" __global__ void qwen35_flash_packed_merge(const float* partials, uint32_t splits,
    const __nv_bfloat16* v_scale, const __nv_bfloat16* q_gate, __nv_bfloat16* out, uint32_t kv) {
    merge_gate<true>(partials, splits, v_scale, q_gate, out, kv);
}

// Qwen3.5 GDN uses contiguous [Q|K|V] and grouped (not interleaved)
// value heads. Sizes here are the geometry validated by Qwen35Binding.
namespace {
constexpr int key_heads = 16, value_heads = 48, head_width = 128;
constexpr int key_width = key_heads * head_width, value_width = value_heads * head_width;
constexpr int conv_width = 2 * key_width + value_width;

__device__ float delta_div(float x, float y) {
    float r;
    asm("div.full.f32 %0,%1,%2;" : "=f"(r) : "f"(x), "f"(y));
    return r;
}

__device__ float delta_dot_fragment(float4 x, float4 y) {
    float sum = fmaf(x.x, y.x, x.y * y.y);
    return fmaf(x.w, y.w, fmaf(x.z, y.z, sum));
}

__device__ float delta_dot(float4 x, float4 y) {
    // Reduction order of packed recurrent decode: four adjacent keys per lane.
    return warp_sum(delta_dot_fragment(x, y));
}

__device__ float4 normalized(const __nv_bfloat16* src, float scale) {
    float4 x = make_float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
    float sum = delta_dot(x, x) + 1e-6f, norm;
    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(norm) : "f"(sum));
    return make_float4(delta_div(x.x, norm) * scale, delta_div(x.y, norm) * scale,
                       delta_div(x.z, norm) * scale, delta_div(x.w, norm) * scale);
}
}  // namespace

// Each lane owns its entire channel history. Products round to BF16 *before*
// the FP32 sum in vLLM's Triton causal_conv1d_update kernel.
extern "C" __global__ void qwen35_delta_conv(
    const __nv_bfloat16* qkv, const __nv_bfloat16* weight, __nv_bfloat16* history,
    uint32_t rows, __nv_bfloat16* filtered, __nv_bfloat16* first, __nv_bfloat16* second, __nv_bfloat16* third
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    __nv_bfloat16 x0 = history[c], x1 = history[conv_width+c], x2 = history[2*conv_width+c];
    const __nv_bfloat16* w = weight + 4*c;
    for (size_t t = 0; t < rows; ++t) {
        size_t index = t * conv_width + c;
        __nv_bfloat16 x3 = qkv[index];
        float sum = float(__hmul(x0, w[0])) + float(__hmul(x1, w[1]))
                  + float(__hmul(x2, w[2])) + float(__hmul(x3, w[3]));
        filtered[index] = __float2bfloat16_rn(delta_div(sum, 1.f + __expf(-sum)));
        x0 = x1; x1 = x2; x2 = x3;
        auto* snapshot = t == 0 ? first : t == 1 ? second : t == 2 ? third : nullptr;
        if (snapshot) {
            snapshot[c] = x0; snapshot[conv_width+c] = x1; snapshot[2*conv_width+c] = x2;
        }
    }
    history[c] = x0; history[conv_width+c] = x1; history[2*conv_width+c] = x2;
}

// For long chunks each CTA can start its own token stripe directly from the
// previous three input rows. The caller commits the final three rows only
// after every CTA has finished reading the incoming history.
extern "C" __global__ void qwen35_delta_conv_prefill(
    const __nv_bfloat16 *qkv, const __nv_bfloat16 *weight, const __nv_bfloat16 *history,
    uint32_t rows, __nv_bfloat16 *filtered) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int stripe = 8;
    const size_t start = size_t(blockIdx.y) * stripe;
    const __nv_bfloat16 *prev = (start ? qkv + (start - 3) * conv_width : history) + c;
    __nv_bfloat16 x0 = prev[0], x1 = prev[conv_width], x2 = prev[2 * conv_width];
    const auto *w = weight + 4 * c;
#pragma unroll
    for (int i = 0; i < stripe; ++i) {
        const size_t t = start + i;
        if (t >= rows) break;
        const size_t index = t * conv_width + c;
        const auto x3 = qkv[index];
        const float sum = float(__hmul(x0, w[0])) + float(__hmul(x1, w[1]))
                        + float(__hmul(x2, w[2])) + float(__hmul(x3, w[3]));
        filtered[index] = __float2bfloat16_rn(delta_div(sum, 1.f + __expf(-sum)));
        x0 = x1; x1 = x2; x2 = x3;
    }
}

extern "C" __global__ void qwen35_delta_prepare(
    const __nv_bfloat16* filtered, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* a_log, const __nv_bfloat16* dt_bias, float4* qk, float2* gates
) {
    size_t t = blockIdx.x;
    int kh = blockIdx.y, lane = threadIdx.x;
    const auto* src = filtered + t * conv_width + kh * head_width + 4*lane;
    float4* dst = qk + (t * 2 * key_heads + kh) * 32 + lane;
    dst[0] = normalized(src, 0.08838834764831844f);  // 1/sqrt(128)
    dst[key_width/4] = normalized(src + key_width, 1.f);
    if (lane < value_heads / key_heads) {
        int vh = kh * (value_heads / key_heads) + lane;
        size_t i = t * value_heads + vh;
        float x = float(a[i]) + float(dt_bias[vh]);
        float dt = x <= 20.f ? logf(1.f + __expf(x)) : x;
        gates[i] = make_float2(__expf(-__expf(float(a_log[vh])) * dt),
                               delta_div(1.f, 1.f + __expf(-float(b[i]))));
    }
}

// Each warp keeps complete key-dimension rows in registers. During prefill
// it reuses the query, key and gate across four independent value rows.
template<int Values>
__device__ void delta_recur_values(
    const __nv_bfloat16* filtered, const float4* qk, const float2* gates,
    float4* matrix, uint32_t rows, __nv_bfloat16* out, float4* first, float4* second, float4* third
) {
    int lane = threadIdx.x % 32, vh = blockIdx.y;
    int v0 = vh * head_width + (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Values;
    int kh = vh / (value_heads / key_heads);
    float4 states[Values];
#pragma unroll
    for (int i = 0; i < Values; ++i) states[i] = matrix[(v0 + i) * 32 + lane];
    for (size_t t = 0; t < rows; ++t) {
        const float4* head = qk + (t * 2 * key_heads + kh) * 32 + lane;
        float4 q = head[0], k = head[key_width/4];
        float2 gate = gates[t * value_heads + vh];
        auto* snapshot = t == 0 ? first : t == 1 ? second : t == 2 ? third : nullptr;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            float4& s = states[i];
            int v = v0 + i;
            s.x *= gate.x; s.y *= gate.x; s.z *= gate.x; s.w *= gate.x;
            float value = float(filtered[t * conv_width + 2 * key_width + v]);
            float residual = (value - delta_dot(s, k)) * gate.y;
            s.x = fmaf(k.x, residual, s.x); s.y = fmaf(k.y, residual, s.y);
            s.z = fmaf(k.z, residual, s.z); s.w = fmaf(k.w, residual, s.w);
            if (snapshot) snapshot[v * 32 + lane] = s;
            float y = delta_dot(s, q);
            if (lane == 0) out[t * value_width + v] = __float2bfloat16_rn(y);
        }
    }
#pragma unroll
    for (int i = 0; i < Values; ++i) matrix[(v0 + i) * 32 + lane] = states[i];
}

extern "C" __global__ void qwen35_delta_recur(
    const __nv_bfloat16* filtered, const float4* qk, const float2* gates,
    float4* matrix, uint32_t rows, __nv_bfloat16* out, float4* first, float4* second, float4* third
) {
    if (rows >= 64)
        delta_recur_values<4>(filtered, qk, gates, matrix, rows, out, first, second, third);
    else
        delta_recur_values<1>(filtered, qk, gates, matrix, rows, out, first, second, third);
}

#include "qwen35_solo.cuh"

namespace {
constexpr int recur_lanes = 2;
constexpr int recur_fragments = 32 / recur_lanes;
constexpr int recur_tokens = 8;
constexpr int recur_values = 128 / recur_lanes;  // 128 threads per CTA
struct RecurTile {
    float4 qk[recur_tokens][64];
    float2 gate[recur_tokens];
    alignas(16) __nv_bfloat16 value[recur_tokens][recur_values];
};

// Each subgroup owns one value row. Do the high-distance butterfly steps in
// registers, then use the same low-distance shuffles as the full-warp dot.
__device__ float recur_dot(const float4 (&state)[recur_fragments],
                           const float4 (&vector)[recur_fragments]) {
    float partial[recur_fragments];
#pragma unroll
    for (int j = 0; j < recur_fragments; ++j)
        partial[j] = delta_dot_fragment(state[j], vector[j]);
#pragma unroll
    for (int distance = recur_fragments / 2; distance; distance /= 2) {
#pragma unroll
        for (int j = 0; j < distance; ++j) partial[j] += partial[j + distance];
    }
    float sum = partial[0];
#pragma unroll
    for (int distance = recur_lanes / 2; distance; distance /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, distance);
    return sum;
}

__device__ void stage_recur_inputs(RecurTile &dst, const float4 *qk, const float2 *gates,
                                   const __nv_bfloat16 *filtered, size_t token, int vh, int v0) {
    for (int i = threadIdx.x; i < recur_tokens * recur_values / 8; i += blockDim.x) {
        int t = i / (recur_values / 8), v = i % (recur_values / 8) * 8;
        const auto *src = filtered + (token + t) * conv_width + 2 * key_width + v0 + v;
        auto addr = static_cast<unsigned>(__cvta_generic_to_shared(&dst.value[t][v]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    }
    if (threadIdx.x < recur_tokens) {
        const auto *src = gates + (token + threadIdx.x) * value_heads + vh;
        auto addr = static_cast<unsigned>(__cvta_generic_to_shared(&dst.gate[threadIdx.x]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(addr), "l"(src) : "memory");
    }
    const int kh = vh / (value_heads / key_heads);
    for (int i = threadIdx.x; i < recur_tokens * 64; i += blockDim.x) {
        int t = i / 64, fragment = i % 64;
        const auto *head = qk + ((token + t) * 2 * key_heads + kh) * 32;
        const auto *src = head + fragment % 32 + (fragment / 32) * (key_width / 4);
        auto addr = static_cast<unsigned>(__cvta_generic_to_shared(&dst.qk[t][fragment]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
}  // namespace

// Checkpoint-free prefill with a whole number of input stripes. One CTA
// stages the next stripe's inputs while consuming this stripe.
extern "C" __global__ void qwen35_delta_recur_prefill(
    const __nv_bfloat16 *__restrict__ filtered, const float4 *__restrict__ qk,
    const float2 *__restrict__ gates, float4 *__restrict__ matrix, uint32_t rows,
    __nv_bfloat16 *__restrict__ out) {
    const int key = threadIdx.x % recur_lanes, vh = blockIdx.y;
    const int v0 = vh * head_width + blockIdx.x * recur_values;
    const int value_lane = threadIdx.x / recur_lanes;
    const int v = v0 + value_lane;
    __shared__ RecurTile cache[2];
    stage_recur_inputs(cache[0], qk, gates, filtered, 0, vh, v0);
    float4 state[recur_fragments];
#pragma unroll
    for (int j = 0; j < recur_fragments; ++j) state[j] = matrix[v * 32 + key + j * recur_lanes];
    for (size_t t = 0; t < rows; t += recur_tokens) {
        int tile = (t / recur_tokens) % 2;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // Current tile is ready; previous tile is free for all writers.
        if (t + recur_tokens < rows)
            stage_recur_inputs(cache[tile ^ 1], qk, gates, filtered, t + recur_tokens, vh, v0);
#pragma unroll
        for (int u = 0; u < recur_tokens; ++u) {
            float4 k[recur_fragments], q[recur_fragments];
            const float2 gate = cache[tile].gate[u];
#pragma unroll
            for (int j = 0; j < recur_fragments; ++j) {
                q[j] = cache[tile].qk[u][key + j * recur_lanes];
                k[j] = cache[tile].qk[u][32 + key + j * recur_lanes];
                auto &s = state[j];
                s.x *= gate.x; s.y *= gate.x; s.z *= gate.x; s.w *= gate.x;
            }
            float value = float(cache[tile].value[u][value_lane]);
            float residual = (value - recur_dot(state, k)) * gate.y;
#pragma unroll
            for (int j = 0; j < recur_fragments; ++j) {
                auto &s = state[j];
                s.x = fmaf(k[j].x, residual, s.x); s.y = fmaf(k[j].y, residual, s.y);
                s.z = fmaf(k[j].z, residual, s.z); s.w = fmaf(k[j].w, residual, s.w);
            }
            float y = recur_dot(state, q);
            if (!key) out[(t + u) * value_width + v] = __float2bfloat16_rn(y);
        }
    }
#pragma unroll
    for (int j = 0; j < recur_fragments; ++j) matrix[v * 32 + key + j * recur_lanes] = state[j];
}

extern "C" __global__ void qwen35_delta_norm(
    const __nv_bfloat16* z, const __nv_bfloat16* weight, float eps, __nv_bfloat16* out
) {
    size_t head = size_t(blockIdx.x) * value_heads + blockIdx.y;
    int d = threadIdx.x * 4;
    size_t start = head * head_width + d;
    float4 x = make_float4(float(out[start]), float(out[start+1]),
                           float(out[start+2]), float(out[start+3]));
    float inv = rsqrtf(delta_dot(x, x) / head_width + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g = float(z[start+i]);
        float swish = g * delta_div(1.f, 1.f + __expf(-g));
        out[start+i] = __float2bfloat16_rn(float(out[start+i]) * inv * float(weight[d+i]) * swish);
    }
}

// Flatten launch coordinates in element units (not bytes).
// A warp reduces one 128-channel head in the native order. Sixteen warps
// cover the 48 heads of a token in three passes, then agree on its FP8 scale.
extern "C" __global__ void qwen35_delta_norm_quant(
    const __nv_bfloat16* z, const __nv_bfloat16* weight, float eps,
    const __nv_bfloat16* recurrent, uint32_t* q, float* scales
) {
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const size_t base = size_t(blockIdx.x) * value_width;
    float values[3][4], amax = 0.f;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const size_t start = base + (h * 16 + warp) * head_width + lane * 4;
        const float4 x = make_float4(float(recurrent[start]), float(recurrent[start + 1]),
                                     float(recurrent[start + 2]), float(recurrent[start + 3]));
        const float inv = rsqrtf(delta_dot(x, x) / head_width + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = float(z[start + j]);
            const float swish = g * delta_div(1.f, 1.f + __expf(-g));
            const float value = float(__float2bfloat16_rn(float(recurrent[start+j]) * inv * float(weight[lane*4+j]) * swish));
            values[h][j] = value;
            amax = fmaxf(amax, fabsf(value));
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    __shared__ float maxima[16];
    if (lane == 0) maxima[warp] = amax;
    __syncthreads();
    amax = maxima[lane % 16];
#pragma unroll
    for (int d = 8; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    const float scale = fmaxf(amax / 448.f, 1.f / (448.f * 512.f));
    if (t == 0) scales[blockIdx.x] = scale;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float *v = values[h];
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] / scale, v[1] / scale), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] / scale, v[3] / scale), __NV_SATFINITE, __NV_E4M3);
        q[base / 4 + h * 512 + t] = lo | (hi << 16);
    }
}

extern "C" __global__ void qwen35_capture_feature(const __nv_bfloat16 *residual,
                                                  const __nv_bfloat16 *branch,
                                                  __nv_bfloat16 *feature, uint32_t row_stride) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t hidden = 5120;
    if (col < hidden) {
        size_t src = size_t(blockIdx.y) * hidden + col;
        feature[size_t(blockIdx.y) * row_stride + col] = __hadd(residual[src], branch[src]);
    }
}

__host__ __device__ constexpr size_t row_offset(uint32_t row, uint32_t width) {
    return size_t(row) * width;
}

// Check the public launchers' arithmetic without requiring large device buffers.
static_assert(row_offset(419431, 5120) == 2147486720ULL);
static_assert(row_offset(UINT32_MAX - 1, 5120) + 5119 == uint64_t(UINT32_MAX) * 5120 - 1);
static_assert(row_offset(UINT32_MAX - 1, 48) + 47 == uint64_t(UINT32_MAX) * 48 - 1);
static_assert(row_offset(UINT32_MAX / 256, 256) + 255 == UINT32_MAX);

// Gemma-style add/RMS: the sum used for normalization stays in FP32;
// only the saved residual and the affine output are rounded to BF16.
extern "C" __global__ void qwen35_hidden_norm(__nv_bfloat16 *residual, const __nv_bfloat16 *branch,
                                              const __nv_bfloat16 *weight, float eps,
                                              __nv_bfloat16 *out) {
    constexpr int width = 5120;
    size_t base = row_offset(blockIdx.x, width);
    // The pinned FP32 mean sums four independent strided vectors, then
    // halves the partials from the full block width down to one lane.
    float sums[4] = {};
    for (int j = threadIdx.x * 4; j < width; j += blockDim.x * 4) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            float x = float(residual[base + j + v]);
            if (branch) x += float(branch[base + j + v]);
            sums[v] += __fmul_rn(x, x);
        }
    }
    __shared__ float partial[512];
    partial[threadIdx.x] = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
    float inv = rsqrtf(__fmul_rn(partial[0], 1.f / width) + eps);
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        float x = float(residual[base + j]);
        if (branch) {
            x += float(branch[base + j]);
            residual[base + j] = __float2bfloat16_rn(x);
        }
        out[base + j] = __float2bfloat16_rn(x * inv * (1.f + float(weight[j])));
    }
}

template<bool Quantize>
__device__ void hidden_norm_vector(__nv_bfloat16 *residual, const __nv_bfloat16 *branch,
                                                     const __nv_bfloat16 *weight, float eps,
                                                     __nv_bfloat16 *out, uint16_t *q = nullptr,
                                                     uint8_t *scales = nullptr, const float *global = nullptr) {
    constexpr int width = 5120;
    size_t base = row_offset(blockIdx.x, width);
    // The pinned FP32 mean sums four independent strided vectors, then
    // halves the partials from the full block width down to one lane.
    float sums[4] = {};
    // Keep the unrounded residual sum for scaling after the reduction.
    float values[3][4];
    const int t = threadIdx.x;
#pragma unroll
    for (int stripe = 0; stripe < 3; stripe++) {
        const int col = (stripe * 512 + t) * 4;
        if (col >= width)
            continue;
        const auto read4 = [](const __nv_bfloat16 *ptr) { return *reinterpret_cast<const uint2 *>(ptr); };
        uint2 r = read4(residual + base + col), b = make_uint2(0, 0);
        if (branch)
            b = read4(branch + base + col);
#pragma unroll
        for (int v = 0; v < 4; v++) {
            unsigned shift = (v % 2) * 16;
            float x = float(__ushort_as_bfloat16(static_cast<unsigned short>((v < 2 ? r.x : r.y) >> shift)));
            if (branch)
                x += float(__ushort_as_bfloat16(static_cast<unsigned short>((v < 2 ? b.x : b.y) >> shift)));
            values[stripe][v] = x;
            sums[v] += __fmul_rn(x, x);
        }
    }
    __shared__ float partial[512];
    float sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    partial[t] = sum;
#pragma unroll
    for (int stride = 256; stride >= 32; stride >>= 1) {
        __syncthreads();
        if (t < stride) {
            sum += partial[t + stride];
            partial[t] = sum;
        }
    }
    // Finish the same binary reduction tree within the first warp.
    if (t < 32) {
#pragma unroll
        for (int stride = 16; stride; stride >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, stride);
        if (!t)
            partial[0] = rsqrtf(__fmul_rn(sum, 1.f / width) + eps);
    }
    __syncthreads();
    float inv = partial[0];
#pragma unroll
    for (int stripe = 0; stripe < 3; stripe++) {
        int col = (stripe * 512 + t) * 4;
        if (col >= width)
            continue;
        auto w = *reinterpret_cast<const uint2 *>(weight + col);
        unsigned short rr[4], yy[4];
#pragma unroll
        for (int v = 0; v < 4; v++) {
            float x = values[stripe][v], weight_v = float(__ushort_as_bfloat16(static_cast<unsigned short>(
                                             (v < 2 ? w.x : w.y) >> ((v % 2) * 16))));
            yy[v] = __bfloat16_as_ushort(__float2bfloat16_rn(x * inv * (1.f + weight_v)));
            rr[v] = __bfloat16_as_ushort(__float2bfloat16_rn(x));
        }
        auto packed = [](const unsigned short *a) {
            return make_uint2(unsigned(a[0]) | (unsigned(a[1]) << 16),
                              unsigned(a[2]) | (unsigned(a[3]) << 16));
        };
        if constexpr (Quantize) {
            float vals[4], peak = 0.f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                vals[v] = float(__ushort_as_bfloat16(yy[v]));
                peak = fmaxf(peak, fabsf(vals[v]));
            }
            // Four consecutive lanes cover the same E2M1 scale group as
            // qwen35_quant_nvfp4. The BF16 rounding above is intentional.
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
            const float divisor = *global;
            __nv_fp8_e4m3 sf(divisor * (peak * reciprocal_ftz(6.f)));
            if (!(t & 3)) scales[(base + col) / 16] = sf.__x;
            const float mul = sf.__x ? reciprocal_ftz(float(sf) * reciprocal_ftz(divisor)) : 0.f;
            uint16_t lo = __nv_cvt_float2_to_fp4x2(make_float2(vals[0] * mul, vals[1] * mul), __NV_E2M1, cudaRoundNearest);
            uint16_t hi = __nv_cvt_float2_to_fp4x2(make_float2(vals[2] * mul, vals[3] * mul), __NV_E2M1, cudaRoundNearest);
            q[(base + col) / 4] = lo | (hi << 8);
        } else {
            *reinterpret_cast<uint2 *>(out + base + col) = packed(yy);
        }
        if (branch)
            *reinterpret_cast<uint2 *>(residual + base + col) = packed(rr);
    }
}

extern "C" __global__ void qwen35_hidden_norm_vector(__nv_bfloat16 *residual, const __nv_bfloat16 *branch,
    const __nv_bfloat16 *weight, float eps, __nv_bfloat16 *out) {
    hidden_norm_vector<false>(residual, branch, weight, eps, out);
}

extern "C" __global__ void qwen35_hidden_norm_nvfp4(__nv_bfloat16 *residual, const __nv_bfloat16 *branch,
    const __nv_bfloat16 *weight, float eps, uint16_t *q, uint8_t *scales, const float *divisor) {
    hidden_norm_vector<true>(residual, branch, weight, eps, nullptr, q, scales, divisor);
}

extern "C" __global__ void qwen35_swiglu(__nv_bfloat16 *gate, const __nv_bfloat16 *up, unsigned n) {
    size_t i = row_offset(blockIdx.x, blockDim.x) + threadIdx.x;
    if (i < n) gate[i] = swiglu_product(gate[i], up[i]);
}

// Two unquantized 48x5120 projections feed each recurrence. Use the same
// ordered FP32 dot for every token irrespective of its surrounding chunk.
extern "C" __global__ void qwen35_delta_ab(const __nv_bfloat16 *x, const __nv_bfloat16 *wa,
                                           const __nv_bfloat16 *wb, __nv_bfloat16 *a,
                                           __nv_bfloat16 *b) {
    int channel = blockIdx.y * 8 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    const auto *w = (channel < 48 ? wa : wb) + row_offset(channel % 48, 5120);
    x += row_offset(blockIdx.x, 5120);
    float acc = 0.f;
    for (int j = lane; j < 5120; j += 32)
        acc = fmaf(float(x[j]), float(w[j]), acc);
    for (int d = 16; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, d);
    if (!lane) (channel < 48 ? a : b)[row_offset(blockIdx.x, 48) + channel % 48] = __float2bfloat16_rn(acc);
}

// One CTA per output channel for decode. All eight warps fetch the two
// vectors, then one warp performs the same ordered dot as qwen35_delta_ab.
extern "C" __global__ void qwen35_delta_ab_decode(const uint4 *x, const uint4 *wa,
                                                  const uint4 *wb, __nv_bfloat16 *a,
                                                  __nv_bfloat16 *b) {
    constexpr int chunks = 5120 / 8;
    const int channel = blockIdx.x, lane = threadIdx.x;
    const auto *w = (channel < 48 ? wa : wb) + (channel % 48) * chunks;
    __shared__ uint4 staged[2 * chunks];
#pragma unroll
    for (int j = lane; j < 2 * chunks; j += 256)
        staged[j] = j < chunks ? x[j] : w[j - chunks];
    __syncthreads();
    if (lane >= 32) return;
    const auto *v = reinterpret_cast<const __nv_bfloat16 *>(staged);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 5120; j += 32)
        acc = fmaf(float(v[j + lane]), float(v[5120 + j + lane]), acc);
    for (int d = 16; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, d);
    if (!lane) (channel < 48 ? a : b)[channel % 48] = __float2bfloat16_rn(acc);
}

// Each lane still accumulates keys lane, lane+32, ... in sequence. Reuse
// the same operands for several independent row/channel pairs in registers.
template<int Tokens, int Channels>
__device__ void delta_ab_tile(const __nv_bfloat16 *x, const __nv_bfloat16 *wa,
                              const __nv_bfloat16 *wb, __nv_bfloat16 *a, __nv_bfloat16 *b,
                              uint32_t row, int channel) {
    const int lane = threadIdx.x % 32;
    x += row_offset(row, 5120);
    const auto *w = (channel < 48 ? wa : wb) + row_offset(channel % 48, 5120);
    static_assert(Channels % 2 == 0);
    float2 acc[Tokens][Channels / 2] = {};
#pragma unroll 4
    for (int j = lane; j < 5120; j += 32) {
        float2 weight[Channels / 2];
#pragma unroll
        for (int c = 0; c < Channels; c += 2)
            weight[c / 2] = make_float2(float(w[c * 5120 + j]), float(w[(c + 1) * 5120 + j]));
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float activation = float(x[t * 5120 + j]);
#pragma unroll
            for (int c = 0; c < Channels / 2; ++c)
                acc[t][c] = __ffma2_rn(make_float2(activation, activation), weight[c], acc[t][c]);
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int c = 0; c < Channels; ++c) {
            float sum = c % 2 ? acc[t][c / 2].y : acc[t][c / 2].x;
            for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
            if (!lane) (channel < 48 ? a : b)[row_offset(row + t, 48) + channel % 48 + c] =
                __float2bfloat16_rn(sum);
        }
    }
}

extern "C" __global__ void qwen35_delta_ab_prefill(const __nv_bfloat16 *x, const __nv_bfloat16 *wa,
                                                   const __nv_bfloat16 *wb, __nv_bfloat16 *a,
                                                   __nv_bfloat16 *b) {
    delta_ab_tile<16, 4>(x, wa, wb, a, b, blockIdx.x * 16,
                          (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * 4);
}

// Keep enough independent warps to cover the GPU for the smaller SoloSpec batch.
extern "C" __global__ void qwen35_delta_ab_block(const __nv_bfloat16 *x, const __nv_bfloat16 *wa,
                                                 const __nv_bfloat16 *wb, __nv_bfloat16 *a,
                                                 __nv_bfloat16 *b) {
    delta_ab_tile<2, 2>(x, wa, wb, a, b, blockIdx.x * 2, blockIdx.y * 2);
}

// One warp per block. Start the ordered BF16 gate dots first so that
// their arithmetic overlaps the larger, bandwidth-bound FP8 projections.
extern "C" __global__ void qwen35_cached_linear_inputs(
    const __nv_bfloat16 *x, const uint32_t *aq, const float *as,
    const fp8_cache::Tile *qkv, const __nv_bfloat16 *qs, const fp8_cache::Tile *z, const __nv_bfloat16 *zs,
    const __nv_bfloat16 *wa, const __nv_bfloat16 *wb, __nv_bfloat16 *out) {
    const unsigned block = blockIdx.x;
    if (block < 48) {
        delta_ab_tile<1, 2>(x, wa, wb, out + 16384, out + 16384 + 48, 0, block * 2);
        return;
    }
    const bool first = block < 48 + 10240 / 8;
    const unsigned start = first ? 0 : 10240;
    fp8_cache::project(aq, first ? qkv : z, as, first ? qs : zs, block - 48 - start/8, out + start, 0);
}

extern "C" __global__ void qwen35_linear_inputs(
    const __nv_bfloat16 *x, const uint32_t *aq, const float *as,
    const uint4 *qkv, const __nv_bfloat16 *qs, const uint4 *z, const __nv_bfloat16 *zs,
    const __nv_bfloat16 *wa, const __nv_bfloat16 *wb, uint32_t rows, __nv_bfloat16 *out) {
    const uint32_t block = blockIdx.x;
    const uint32_t gate_blocks = rows == 1 ? 48 : 48 * 16;
    if (block < gate_blocks) {
        auto *a = out + rows * 16384;
        auto *b = a + rows * 48;
        if (rows == 1)
            delta_ab_tile<1, 2>(x, wa, wb, a, b, 0, block * 2);
        else
            delta_ab_tile<2, 2>(x, wa, wb, a, b, block % 16 * 2, block / 16 * 2);
        return;
    }
    // Keep distinct [rows, width] matrices for convolution and gating.
    const bool first = block < gate_blocks + 10240 / 8;
    const uint32_t start = first ? 0 : 10240;
    const uint32_t width = first ? 10240 : 6144;
    const auto *w = first ? qkv : z;
    const auto *scale = first ? qs : zs;
    const uint32_t base = gate_blocks + start / 8;
    out += rows * start;
    if (rows == 1)
        fp8_decode<1, 4>(aq, w, as, scale, 1, 5120, width, out, 0, base);
    else
        fp8_decode<2, 4>(aq, w, as, scale, 32, 5120, width, out, 0, base);
}
