// One warp consumes eight 5120-byte rows in forty 128-column stripes.
// Most E4M3 weights have bit 6 set. Transpose that bit into a 32-bit mask
// per lane and encode up to three exceptions as positions. Dense stripes
// retain the whole mask. No change to E4M3 values or MMA order.
namespace fp8_cache {
constexpr unsigned stripes = 40, warps = 512 / 8;
constexpr unsigned count = stripes * warps;
struct Tile {
    uint32_t data[count][224]; // 7 words/lane, grouped into 4 + 2 + 1
    uint16_t code[count][32];
    uint16_t high[count][32];
    uint64_t dense[warps];
};
static_assert(sizeof(Tile) == 512 * 5120 + warps * 8);

extern "C" __global__ void qwen35_cache_fp8(const uint4 *weights, Tile *cache) {
    const unsigned warp = blockIdx.x % warps, lane = threadIdx.x;
    const unsigned tile = blockIdx.x / warps;
    auto &dst = cache[tile];
    weights += tile * count * 64 + warp * 32 + lane;
    uint64_t dense = 0;
    for (unsigned s = 0; s < stripes; ++s) {
        const unsigned i = s * warps + warp;
        const uint4 a = weights[(2 * s) * warps * 32], b = weights[(2 * s + 1) * warps * 32];
        uint32_t v[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        uint32_t mask = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mask |= ((~v[j] & 0x40404040u) >> 6) << j;
        // Hide the seven remaining bits of the last word in the vacated slots.
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            unsigned bits = j == 6 ? v[7] >> 1 : v[7] << (6 - j);
            v[j] = (v[j] & 0xbfbfbfbfu) | (bits & 0x40404040u);
        }
        auto *p = dst.data[i];
        reinterpret_cast<uint4 *>(p)[lane] = make_uint4(v[0],v[1],v[2],v[3]);
        reinterpret_cast<uint2 *>(p + 128)[lane] = make_uint2(v[4],v[5]);
        p[192 + lane] = v[6];
        if (__any_sync(0xffffffff, __popc(mask) > 3)) {
            dense |= 1ull << s;
            dst.code[i][lane] = mask;
            dst.high[i][lane] = mask >> 16;
        } else {
            // XOR a pair of identical positions to encode an empty pair.
            unsigned odd = __popc(mask) & 1;
            unsigned third = odd ? __ffs(mask) - 1 : 0;
            unsigned pair = odd ? mask & (mask - 1) : mask;
            unsigned first = pair ? __ffs(pair) - 1 : 0;
            unsigned second = pair ? 31 - __clz(pair) : 0;
            dst.code[i][lane] = first | second << 5 | third << 10 | odd << 15;
        }
    }
    if (!lane) dst.dense[warp] = dense;
}

__device__ __forceinline__ void project(
    const uint32_t *aq, const Tile *cache, const float *as, const __nv_bfloat16 *ws,
    unsigned block, void *out, int wide) {
    const unsigned lane = threadIdx.x, sub = lane % 4;
    const auto &tile = cache[block / warps];
    const unsigned warp = block % warps;
    const uint64_t dense = tile.dense[warp];
    float c[4] = {};
#pragma unroll 2
    for (unsigned s = 0; s < stripes; ++s) {
        const unsigned i = s * warps + warp;
        const auto *p = tile.data[i];
        uint4 a = reinterpret_cast<const uint4 *>(p)[lane];
        uint2 b = reinterpret_cast<const uint2 *>(p + 128)[lane];
        uint32_t v[8] = {a.x,a.y,a.z,a.w,b.x,b.y,p[192 + lane],0};
        unsigned code = tile.code[i][lane];
        unsigned mask = (1u << (code & 31)) ^ (1u << ((code >> 5) & 31))
                      ^ ((code >> 15) << ((code >> 10) & 31));
        if (dense & (1ull << s)) mask = code | (unsigned(tile.high[i][lane]) << 16);
#pragma unroll
        for (int j = 0; j < 7; ++j)
            v[7] |= ((v[j] & 0x40404040u) >> 6) << (j == 6 ? 7 : j);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned bits = j == 7 ? mask >> 1 : mask << (6 - j);
            v[j] = (v[j] & 0xbfbfbfbfu) | (~bits & 0x40404040u);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned word = s * 32 + j * 8 + sub;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                         "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(aq[word]), "r"(aq[word + 4]), "r"(v[2*j]), "r"(v[2*j+1]));
        }
    }
    if (lane < 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned col = block * 8 + sub * 2 + j;
            auto value = __float2bfloat16_rn(c[j] * __bfloat162float(ws[col]) * as[0]);
            if (wide) static_cast<float *>(out)[col] = __bfloat162float(value);
            else static_cast<__nv_bfloat16 *>(out)[col] = value;
        }
    }
}

extern "C" __global__ void qwen35_project_fp8_cached(
    const uint32_t *aq, const Tile *w, const float *as, const __nv_bfloat16 *ws, void *out, int wide) {
    project(aq, w, as, ws, blockIdx.x, out, wide);
}
} // namespace fp8_cache
