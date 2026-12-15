// Long causal attention. Eight packed or four unpacked warps share K/V; each warp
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

// E4M3 values are exactly representable in FP16. Using FP16 here lets a
// single value MMA retain ten fraction bits in P while softmax stays FP32.
__device__ __forceinline__ uint32_t flash_values2(uint16_t bits) {
    uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(pair) : "h"(bits));
    return pair;
}

__device__ __forceinline__ uint4 flash_values8(uint2 x) {
    return make_uint4(flash_values2(x.x), flash_values2(x.x >> 16),
                      flash_values2(x.y), flash_values2(x.y >> 16));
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

// The grouped SoloSpec prefix only visits complete, contiguous 32-row
// stripes. Stage their two 8 KiB FP8 planes while MMA uses the expanded
// previous stripe. Each of 128 threads copies 16 bytes from four rows.
__device__ __forceinline__ void flash_prefix_stage(uint2 (&stage)[2][1024],
    const uint2* keys, const uint2* values, size_t start, unsigned kv, uint32_t skip) {
    // Sparse drafts omit whole stripes after the first 1024 keys.
    const size_t source = start + (start >= 1024 ? skip : 0);
#pragma unroll
    for (int i = threadIdx.x * 2; i < 1024; i += 256) {
        size_t offset = ((source + i / 32) * 4 + kv) * 32 + i % 32;
        uint32_t k = __cvta_generic_to_shared(&stage[0][i]);
        uint32_t v = __cvta_generic_to_shared(&stage[1][i]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(k), "l"(keys + offset) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(v), "l"(values + offset) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// The packer puts a full 32-token stripe in contiguous MMA lane order.
// Alternate K (even phase) and V (odd phase) on one transaction barrier.
__device__ __forceinline__ void flash_stage(uint4 (&tile)[32][32], const uint2* packed,
                                           size_t start, uint32_t bar) {
    if (threadIdx.x == 0) {
        uint32_t addr = __cvta_generic_to_shared(tile);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %3;"
                     "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], %3, [%0];"
                     :: "r"(bar), "r"(addr), "l"(packed + start * 64), "n"(sizeof(tile)) : "memory");
    }
}

__device__ __forceinline__ void flash_wait_stage(uint32_t bar, unsigned parity) {
    // Finish reading the other tile before allowing an async overwrite.
    // Every warp waits for this copy, but only the issuer must wait for
    // all readers before starting the next copy (and advancing the phase).
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("{ .reg .pred done; wait_stage: "
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; "
                 "@!done bra wait_stage; }" :: "r"(bar), "r"(parity) : "memory");
    if (threadIdx.x < 32)
        asm volatile("barrier.sync 1, 256;" ::: "memory");
    else
        asm volatile("barrier.arrive 1, 256;" ::: "memory");
}
}  // namespace

// Pack a KV head once per prompt chunk in the lane layout of the two MMA
// operands. V is transposed while in shared memory. The persistent cache
// remains E4M3 in native token/head/channel order.
extern "C" __global__ void qwen35_flash_pack(const uint2* keys, const uint2* values,
    uint32_t visible, uint32_t kv, uint4* packed_k, uint4* packed_v) {
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    __shared__ uint4 sk[16][32], sv[16][32];
#pragma unroll
    for (int i = t; i < 16 * 32; i += 128) {
        int r = i / 32, chunk = i % 32;
        size_t pos = size_t(blockIdx.x) * 16 + r, offset = (pos * 4 + kv) * 32 + chunk;
        uint2 zero = make_uint2(0, 0);
        sk[r][chunk ^ (r % 8)] = flash_unpack8(pos < visible ? keys[offset] : zero);
        sv[r][chunk ^ (r % 8)] = flash_values8(pos < visible ? values[offset] : zero);
    }
    __syncthreads();
#pragma unroll
    for (int d = warp; d < 16; d += 4) {
        int chunk = (2 * d + lane / 8 % 2) ^ (lane % 8);
        uint2 k0 = flash_load<false>(&sk[lane % 8][chunk]);
        uint2 k1 = flash_load<false>(&sk[lane % 8 + 8][chunk]);
        uint2 v0 = flash_load<true>(&sv[lane % 16][(d * 2) ^ (lane % 8)]);
        uint2 v1 = flash_load<true>(&sv[lane % 16][(d * 2 + 1) ^ (lane % 8)]);
        size_t index = (size_t(blockIdx.x) * 16 + d) * 32 + lane;
        packed_k[index] = make_uint4(k0.x, k0.y, k1.x, k1.y);
        packed_v[index] = make_uint4(v0.x, v0.y, v1.x, v1.y);
    }
}

enum class FlashMode { Causal, Node, Prefix, Tail };

template <bool Packed, int ValueWarps = 1, bool SharedScores = false, FlashMode Mode = FlashMode::Causal>
__device__ __forceinline__ void flash_body(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, uint32_t rows, float* partials, unsigned kv,
    uint32_t prefix = 0, const int* path = nullptr, uint32_t skip = 0
) {
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, group = lane / 4, sub = lane % 4;
    constexpr bool grouped = Mode == FlashMode::Prefix;
    constexpr bool tail = Mode == FlashMode::Tail;
    constexpr bool node = Mode == FlashMode::Node || tail;
    const unsigned split = tail ? 3 : blockIdx.y % 4;
    const size_t query_pos = grouped ? 0 : position;
    const size_t first = query_pos * 6;
    constexpr int block_threads = Packed || ValueWarps == 8 ? 256 : 128;
    constexpr int query_tile = (block_threads / 32 / ValueWarps) * 16;
    const size_t tile = node ? first : first / query_tile * query_tile + size_t(blockIdx.x) * query_tile;
    const size_t base = (grouped ? size_t(position) * 6 : tile) / 64 * 64;
    const size_t index = tile + (warp / ValueWarps) * 16 + group;
    constexpr int channels = 32 / ValueWarps;
    uint32_t q[16][4];
    size_t visible[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t head = index + r * 8;
        visible[r] = grouped ? prefix : head / 6 + 1;
        const size_t safe = min(max(head, first), first + size_t(rows) * 6 - 1);
        const auto* src = query + ((safe / 6 - query_pos) * 24 + kv * 6 + safe % 6) * 128 + sub;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            q[d][r] = src[d * 8]; q[d][r + 2] = src[d * 8 + 4];
        }
    }
    // 256 tokens contain an integral number of 64- and 128-query tiles. Therefore
    // the four partition spans coincide for every query in this CTA.
    const size_t span = (base / 6 / 256 + 1) * 64;
    // Only the last split can touch the tree. Stop before the first
    // mixed stripe so its softmax and MMA reductions stay in causal order.
    const size_t whole = size_t(prefix) / 32 * 32;
    // Don't read past the packed planes when only part of the last tile is live.
    const size_t bound = Packed ? min((tile + query_tile - 1) / 6 + 1, size_t(position) + rows)
                                : (base + 63) / 6 + 1;
    const size_t end = min((split + 1) * span, grouped ? whole : bound);
    const float scale = float(*k_scale) * (1.f / 16.f);
    const float scale_log2 = scale * 1.4426950408889634f;
    float maxima[2] = {-INFINITY, -INFINITY}, denom[2] = {}, output[channels][4] = {};
    __shared__ uint4 sk[32][32], sv[32][32];
    __shared__ __align__(16) uint2 stage[2][1024];
    __shared__ float4 score_tile[SharedScores ? 4 : 1][32];
    if constexpr (tail) {
        // One node, six real heads. The prefix left the unscaled running
        // maximum and FP32 accumulators in the usual split-3 output slots.
        const float* p = partials + ((kv * 6 + min(group, 5)) * 4 + split) * 258;
        maxima[0] = p[256];
        denom[0] = p[257];
#pragma unroll
        for (int i = 0; i < channels; ++i) {
            int offset = ((warp % ValueWarps) * channels + i) * 8 + sub * 2;
            output[i][0] = p[offset];
            output[i][1] = p[offset + 1];
        }
    }
    __shared__ uint64_t ready;
    uint32_t bar = __cvta_generic_to_shared(&ready);
    if constexpr (Packed) {
        static_assert(ValueWarps == 1 && Mode == FlashMode::Causal);
        if (t == 0)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; fence.proxy.async.shared::cta;"
                         :: "r"(bar) : "memory");
        __syncthreads();
        if (split * span < end) flash_stage(sk, keys, split * span, bar);
    } else if constexpr (grouped) {
        static_assert(block_threads == 128);
        if (split * span < end) flash_prefix_stage(stage, keys, values, split * span, kv, skip);
    }
    for (size_t start = tail ? whole : split * span; start < end; start += 32) {
        // Overlap this stripe's V copy with the score MMAs and softmax.
        if constexpr (Packed) {
            flash_wait_stage(bar, 0);
            flash_stage(sv, values, start, bar);
        } else if constexpr (grouped) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
#pragma unroll
        for (int i = t; !Packed && i < 32 * 32; i += block_threads) {
            int row = i / 32, chunk = i % 32;
            uint2 k, v;
            if constexpr (grouped) {
                k = stage[0][i];
                v = stage[1][i];
            } else {
                size_t pos = start + row;
                bool live = pos < size_t(position) + rows;
                size_t source = node && live ? solo_row(pos, prefix, path) : pos;
                size_t offset = (source * 4 + kv) * 32 + chunk;
                k = live ? keys[offset] : make_uint2(0, 0);
                v = live ? values[offset] : make_uint2(0, 0);
            }
            sk[row][chunk ^ (row % 8)] = flash_unpack8(k);
            sv[row][chunk ^ (row % 8)] = flash_values8(v);
        }
        if constexpr (!Packed) __syncthreads();
        if constexpr (grouped) {
            if (start + 32 < end) flash_prefix_stage(stage, keys, values, start + 32, kv, skip);
        }
        float scores[4][4] = {};
        if constexpr (SharedScores) {
            if (warp < 4) {
                float local[4] = {};
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    uint2 k = flash_load<false>(&sk[warp * 8 + lane % 8][(2 * d + lane / 8 % 2) ^ (lane % 8)]);
                    flash_mma(local, q[d][0], q[d][1], q[d][2], q[d][3], k);
                }
                score_tile[warp][lane] = make_float4(local[0], local[1], local[2], local[3]);
            }
            __syncthreads();
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float4 s = score_tile[n][lane];
                scores[n][0] = s.x; scores[n][1] = s.y;
                scores[n][2] = s.z; scores[n][3] = s.w;
            }
        } else {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint2 k;
                if constexpr (Packed) {
                    uint4 v = sk[(n / 2) * 16 + d][lane];
                    k = n % 2 ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
                } else {
                    k = flash_load<false>(&sk[n * 8 + lane % 8][(2 * d + lane / 8 % 2) ^ (lane % 8)]);
                }
                flash_mma(scores[n], q[d][0], q[d][1], q[d][2], q[d][3], k);
            }
        }
        }
        uint32_t probabilities[4][2];
        float old[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = maxima[r];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n * 8 + sub * 2 + j;
                    // Only the stripes intersecting the query tile can need
                    // masking. For those, the signed distance fits in an int
                    // and may be negative for the first half of a packed tile.
                    if (Packed ? (start + 32 > tile / 6 && col >= int(int64_t(visible[r]) - int64_t(start)))
                               : !grouped && start + col >= visible[r])
                        scores[n][r * 2 + j] = -INFINITY;
                    m = fmaxf(m, scores[n][r * 2 + j]);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            const float m_scaled = fmaxf(m * scale_log2, -3.402823466e38f);
            old[r] = m == maxima[r] ? 1.f : flash_exp2(fmaf(maxima[r], scale_log2, -m_scaled));
            maxima[r] = m;
            float sum = 0.f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                float a = flash_exp2(fmaf(scores[n][r * 2], scale_log2, -m_scaled));
                float b = flash_exp2(fmaf(scores[n][r * 2 + 1], scale_log2, -m_scaled));
                asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(probabilities[n][r]) : "f"(b), "f"(a));
                sum += a + b;
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            denom[r] = fmaf(denom[r], old[r], sum);
        }
        if constexpr (Packed) {
            // V is ready and K is free. Fetch the next K during PV.
            flash_wait_stage(bar, 1);
            if (start + 32 < end) flash_stage(sk, keys, start + 32, bar);
            // A stripe spans 192 queries, aligned to 16-query warps. Only
            // the last stripe can be wholly masked for a warp. Leave after
            // its final barrier so adding zero cannot turn -0 into +0.
            if (start >= visible[0]) break;
        }
#pragma unroll
        for (int i = 0; i < channels; ++i) {
            const int c = (warp % ValueWarps) * channels + i;
            float tile[4] = {};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint2 v;
                if constexpr (Packed) {
                    uint4 x = sv[k * 16 + c / 2][lane];
                    v = c % 2 ? make_uint2(x.z, x.w) : make_uint2(x.x, x.y);
                } else {
                    v = flash_load<true>(&sv[k * 16 + lane % 16][c ^ (lane % 8)]);
                }
                auto a = probabilities[2 * k], b = probabilities[2 * k + 1];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(tile[0]), "+f"(tile[1]), "+f"(tile[2]), "+f"(tile[3])
                    : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]), "r"(v.x), "r"(v.y));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                output[i][j] = fmaf(output[i][j], old[j / 2], tile[j]);
        }
        if constexpr (!Packed) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t head = index + r * 8;
        // Prefix tiles can also be partial when decoding a single row.
        if (head < first || head >= first + size_t(rows) * 6) continue;
        if constexpr (grouped) {
            // At a split crossing each width computes the entire query tile,
            // but only the width matching this node may publish its partials.
            if (path && (prefix + path[head / 6 * 33]) / 256 != position / 256) continue;
        }
        size_t slot = (head / 6 - query_pos) * (Packed ? 6 : 24) + (Packed ? 0 : kv * 6) + head % 6;
        float* out = partials + (slot * 4 + split) * 258;
#pragma unroll
        for (int i = 0; i < channels; ++i) {
            const int c = (warp % ValueWarps) * channels + i;
            out[c * 8 + sub * 2] = output[i][r * 2];
            out[c * 8 + sub * 2 + 1] = output[i][r * 2 + 1];
        }
        if (sub == 0 && warp % ValueWarps == 0) {
            out[256] = grouped && split == 3 ? maxima[r] : maxima[r] * scale;
            out[257] = denom[r];
        }
    }
}

extern "C" __global__ void qwen35_flash(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, uint32_t rows, float* partials) {
    flash_body<false>(query, keys, values, k_scale, position, rows, partials, blockIdx.y / 4);
}

extern "C" __global__ void qwen35_flash_packed(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, uint32_t rows, float* partials, uint32_t kv) {
    flash_body<true>(query, keys, values, k_scale, position, rows, partials, kv);
}

// For small query batches, spend four warps on the value channels of a
// single 16-query tile. Keep the same absolute key bounds and reduction order.
extern "C" __global__ void qwen35_flash_verify(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, uint32_t rows, float* partials) {
    flash_body<false, 4>(query, keys, values, k_scale, position, rows, partials, blockIdx.y / 4);
}

extern "C" __global__ void qwen35_flash_verify_long(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, uint32_t rows, float* partials) {
    flash_body<false, 8>(query, keys, values, k_scale, position, rows, partials, blockIdx.y / 4);
}

extern "C" __global__ void qwen35_flash_verify_64k(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, uint32_t rows, float* partials) {
    flash_body<false, 8, true>(query, keys, values, k_scale, position, rows, partials, blockIdx.y / 4);
}

// Only six queries per KV head. Stage whole prefix stripes asynchronously,
// then continue split 3 through the residual stripe including the current key.
extern "C" __global__ void qwen35_flash_prefix_one(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, float* partials) {
    flash_body<false, 2, false, FlashMode::Prefix>(query, keys, values, k_scale,
        position, 1, partials, blockIdx.y / 4, position);
}

extern "C" __global__ void qwen35_flash_tail_one(
    const uint32_t* query, const uint2* keys, const uint2* values, const __nv_bfloat16* k_scale,
    uint32_t position, float* partials) {
    flash_body<false, 4, false, FlashMode::Tail>(query, keys, values, k_scale,
        position, 1, partials, blockIdx.y, position);
}
