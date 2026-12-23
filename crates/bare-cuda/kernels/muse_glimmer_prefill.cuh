// Dynamic shared memory of the staged kernels; align for swizzled TMA tiles.
extern __shared__ __align__(1024) unsigned char storage[];

// The BF16 projections use 16-row slices to avoid spilling registers.
PROJ(16, 1)
DP(16)

// Same quantization as pack_int, in the native FP4 format. Every 32-row block
// is self-contained and starts at its BF16 row offset: nibbles, then scales.
// wide_mma's lane chains are contiguous, and a lane's MMA operand is one uint4.
extern "C" __global__ void pack_mma32(const bf *x, unsigned *dst, int n, float global,
                                      int k) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float a = float(x[j]), mx = fabsf(a);
    for (int d = 8; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d, 16));
    __nv_fp8_e4m3 code = __nv_fp8_e4m3(fmaxf(mx / (6.f * global), 1.f / 512.f));
    unsigned word = __nv_fp4_e2m1(a / (float(code) * global)).__x & 15;
#pragma unroll
    for (int d = 1; d < 8; d *= 2)
        word |= __shfl_down_sync(0xffffffff, word, d) << 4 * d;
    int row = j / k, chunk = j % k / 64, i = j % 64 / 8;
    dst += size_t(row / 32) * 16 * k;
    row %= 32;
    chunk = chunk % 8 * (k / 512) + chunk / 8;
    if (!(j & 7))
        dst[(chunk * 64 + row / 16 * 32 + row % 8 * 4 + i % 4) * 4 + i / 4 * 2 + row / 8 % 2] = word;
    if (!(j & 15))
        reinterpret_cast<uint8_t *>(dst + 4 * k)[(chunk * 32 + row) * 4 + i / 2] = code.__x;
}

// Copy one 16-byte fragment into shared memory without stalling the thread.
__device__ __forceinline__ void stage16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(
                     uint32_t(__cvta_generic_to_shared(dst))),
                 "l"(src)
                 : "memory");
}
__device__ __forceinline__ void stage_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
// Wait for all but the last N committed groups.
template <int N>
__device__ __forceinline__ void stage_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Transaction barriers for bulk copies: one per stage, armed by one thread.
__device__ __forceinline__ uint32_t smem(const void *p) {
    return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void bar_init(uint64_t *bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_wait(const uint64_t *bar, int parity) {
    asm volatile("{ .reg .pred done; wait_bar: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; "
                 "@!done bra wait_bar; }" ::"r"(smem(bar)), "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void bar_expect(uint64_t *bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem(bar)), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t *bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem(bar)) : "memory");
}
__device__ __forceinline__ void bulk_copy(void *dst, const void *src, int bytes, uint64_t *bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem(dst)),
                 "l"(src), "r"(bytes), "r"(smem(bar))
                 : "memory");
}
// Finish this proxy's accesses before bulk copies overwrite the memory.
__device__ __forceinline__ void proxy_fence() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// E4M3 bits to FP32. Scaling an FP32 whose exponent field holds the E4M3
// exponent also maps subnormals correctly. NaN is not a valid block scale.
__device__ __forceinline__ float scale_e4m3(unsigned bits) {
    return __uint_as_float(bits << 20) * 0x1p120f;
}

// FP4 E2M1 nibble to FP32 bits: the value's BF16 high and low bytes come
// from two eight-entry byte tables. Exact, like the conversion it replaces.
__device__ __forceinline__ void unpack_fp4(unsigned w, unsigned &lo, unsigned &hi) {
    unsigned sel = w & 0x7777;
    unsigned h = __byte_perm(0x3f3f3f00, 0x40404040, sel);
    unsigned l = __byte_perm(0xc0800000, 0xc0804000, sel);
    lo = __byte_perm(l, h, 0x5140) | ((w & 8) << 12) | ((w & 0x80) << 24);
    hi = __byte_perm(l, h, 0x7362) | ((w & 0x800) << 4) | ((w & 0x8000) << 16);
}

// 32 tokens x 16 channels of a BF16-activation projection. A lane owns the
// same 16-element groups as in proj(), for 8 tokens x 8 channels, and runs the
// same FP32 operations on them. Only the operands' location differs: inputs
// and unpacked weights are staged once for all eight warps. A slot holds half
// of every group in a 512-input stripe. Each thread unpacks its share of the
// next slot's weights before it multiplies the current one.
struct WideProj {
    uint2 x[3][2][32][32];   // [slot][word pair][token][lane]
    float4 a[2][16][2][32]; // [slot][channel][word pair][lane]
    uint2 w[3][16][32];     // [stripe][channel][lane], packed
    uint8_t sc[3][16][32];
};

// Transpose BF16 rows into the stage layout above, one 32 KiB stripe per 512
// inputs of a 32-row block. Adjacent lanes then read adjacent words: in
// row-major order they would contend for four of the 32 memory banks.
extern "C" __global__ void pack_wide(const unsigned *x, uint2 *out, int k, int rows) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    int col = i % (k / 4), row = i / (k / 4);
    if (row >= rows)
        return;
    int group = col / 4, j = col % 4;
    x += size_t(row) * (k / 2) + group * 8 + j;
    out += size_t(row / 32) * 8 * k + (group / 32 * 4 + j) * 1024 + row % 32 * 32 + group % 32;
    *out = make_uint2(x[0], x[4]);
}

extern "C" __global__ __launch_bounds__(256) void wide_proj(
    const uint4 *__restrict__ x, const uint2 *__restrict__ w, const uint8_t *__restrict__ sc,
    const float *g, int k, int n, bf *y, Stripes order) {
    auto &m = *reinterpret_cast<WideProj *>(storage);
    __shared__ uint64_t ready[3];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int token = blockIdx.x * 32, channel = blockIdx.y * 16;
    int first = warp / 4 * 8, row = warp % 4 * 8, stripes = k / 512;
    x += size_t(token) * (k / 8);
    // Each lane keeps one block of every 512 inputs, for two rows of a group.
    const int step = order.step(), next = order.group ? 16 : k / 16;
    const size_t first_block = order.row(channel + 2 * warp, k) + lane % 16 + lane / 16 * step;
    w += first_block;
    sc += first_block;
    auto fetch = [&](int i) {
        bar_expect(&ready[i % 3], sizeof(m.x[0]));
        bulk_copy(m.x[i % 3], x + i * 1024, sizeof(m.x[0]), &ready[i % 3]);
    };
    if (!threadIdx.x) {
#pragma unroll
        for (int i = 0; i < 3; i++)
            bar_init(&ready[i], 1);
        proxy_fence();
        fetch(0);
        fetch(1);
    }
    // Asynchronous copies: the compiler would wait for plain loads at the next
    // branch. Each thread reads back only what it staged.
    auto stage = [&](int stripe) {
        if (stripe < stripes) {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                int at = stripe * 2 * step + c * next, slot = stripe % 3;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(
                                 smem(&m.w[slot][2 * warp + c][lane])),
                             "l"(w + at)
                             : "memory");
                if (lane % 4 == 0)
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(
                                     smem(&m.sc[slot][2 * warp + c][lane])),
                                 "l"(sc + at)
                                 : "memory");
            }
        }
        stage_commit();
    };
    auto unpack = [&](int stripe, int i) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint2 v = m.w[stripe % 3][2 * warp + c][lane];
            float scale = scale_e4m3(m.sc[stripe % 3][2 * warp + c][lane]);
            unsigned p[4];
            unpack_fp4(v.x >> i * 16, p[0], p[1]);
            unpack_fp4(v.y >> i * 16, p[2], p[3]);
#pragma unroll
            for (int j = 0; j < 2; j++)
                m.a[i][2 * warp + c][j][lane] = make_float4(
                    __uint_as_float(p[j] << 16) * scale,
                    __uint_as_float(p[j] & 0xffff0000) * scale,
                    __uint_as_float(p[2 + j] << 16) * scale,
                    __uint_as_float(p[2 + j] & 0xffff0000) * scale);
        }
    };
    stage(0);
    stage(1);
    stage_wait<1>();
    __syncthreads(); // Scales are staged four at a time.
    unpack(0, 0);
    float acc[2][32] = {}, sum[2][32];
#pragma unroll 1
    for (int stripe = 0; stripe < stripes; stripe++) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            int i = 2 * stripe + half;
            if (half)
                stage_wait<1>();
            __syncthreads();
            if (!threadIdx.x && i + 2 < 2 * stripes)
                fetch(i + 2);
            if (!half) {
                unpack(stripe, 1);
                stage(stripe + 2);
            } else {
                if (stripe + 1 < stripes)
                    unpack(stripe + 1, 0);
            }
            bar_wait(&ready[i % 3], i / 3 & 1);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float f[8][4];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    uint2 p = m.x[i % 3][j][row + q][lane];
                    f[q][0] = __uint_as_float(p.x << 16);
                    f[q][1] = __uint_as_float(p.x & 0xffff0000);
                    f[q][2] = __uint_as_float(p.y << 16);
                    f[q][3] = __uint_as_float(p.y & 0xffff0000);
                }
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    float4 a = m.a[half][first + c][j][lane];
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        float v = f[q][1] * a.y;
                        v = __fmaf_rn(f[q][0], a.x, v);
                        v = __fmaf_rn(f[q][2], a.z, v);
                        v = __fmaf_rn(f[q][3], a.w, v);
                        float &s = sum[q / 4][c * 4 + q % 4];
                        s = half || j ? s + v : v;
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 64; i++)
            acc[i / 32][i % 32] += sum[i / 32][i % 32];
    }
#pragma unroll
    for (int q = 0; q < 2; q++)
        y[size_t(token + row + q * 4 + lane % 4) * n + channel + first + lane / 4] =
            bf(warp_sum32(acc[q]) * g[0]);
}

// 64 tokens x 32 channels from the original packed weights. The FP4 MMA rounds
// its sums toward zero, so it cannot accumulate like intdot. But the product of
// a single 16-element block and its two scales has at most 20 significant bits
// and is exact. Masking the other blocks' scales yields one such product, and
// the correctly rounded FADD after it equals intdot's fused multiply-add.
//
// Each group accumulates in its own lane chain, then in warp_sum's tree. A warp
// tile finishes four of the 32 chains at a time, in the order of that tree, so
// it holds at most three partial results for each of them.
struct MmaStage {
    static constexpr int groups = 4, count = 4;
    uint4 x[2][groups][2][32]; // [32-row block][group][16-row slice][lane]
    unsigned xs[2][groups][32];
    uint4 w[groups][32][2];
    unsigned sc[3][groups][32];
};
__device__ __forceinline__ void block_product(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1,
                                              uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%12,%12,%12,%12}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "f"(0.f));
#else
    __trap();
#endif
}
extern "C" __global__ __launch_bounds__(512) void wide_mma(
    const uint4 *__restrict__ x, const uint4 *__restrict__ w, const uint8_t *__restrict__ sc,
    const float *g, int k, int n, bf *y, int rows, int group, int six) {
    constexpr int G = MmaStage::groups, S = MmaStage::count;
    auto *stage = reinterpret_cast<MmaStage *>(storage);
    __shared__ uint64_t ready[S];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int token = blockIdx.x * 64, channel = blockIdx.y * 32;
    const int slice = warp / 4, first = warp % 4 * 8, i = lane / 4, j = lane % 4;
    const int blocks = min(2, (rows - token) / 32), chain = k / 512;
    const int units = (chain + G - 1) / G;
    x += size_t(token) * (k / 8);
    // A group of zero selects the canonical row-major projection.
    const int start = group ? channel / group * group * (k / 256) + channel % group : 0;
    auto fetch = [&](int unit) {
        if (unit < 8 * units) {
            MmaStage &s = stage[unit % S];
            // Bit-reversed: warp_sum first pairs lanes 16 apart, then 8, then 4.
            int u = unit / units, z = (u & 1) << 2 | (u & 2) | u >> 2;
            int b0 = unit % units * G, count = min(G, chain - b0);
            if (!tid) {
                uint64_t *bar = &ready[unit % S];
                bar_expect(bar, count * blocks * (sizeof(s.x[0][0]) + sizeof(s.xs[0][0])));
                for (int c = 0; c < blocks; c++) {
                    const uint4 *from = x + size_t(c) * 4 * k;
                    int at = z * chain + b0;
                    bulk_copy(s.x[c], from + at * 64, count * sizeof(s.x[0][0]), bar);
                    bulk_copy(s.xs[c], from + k + at * 8, count * sizeof(s.xs[0][0]), bar);
                }
            }
            int b = tid / 64, e = tid % 64;
            if (b < count) {
                int idx = start + (2 * (b0 + b) + z / 4) * group + e / 2;
                size_t at = group ? idx * 8 + (z % 4) * 2
                                  : size_t(channel + e / 2) * (k / 32) + (b0 + b) * 16 + z * 2;
                stage16(&s.w[b][e / 2][e % 2], w + at + e % 2);
            }
            // Prefetch all three scale planes alongside the weights.
            const int plane = warp / G, stripe = warp % G;
            if (plane < (six ? 3 : 1) && stripe < count) {
                int idx = start + (2 * (b0 + stripe) + z / 4) * group + lane;
                size_t at = group ? idx * 4 + z % 4
                                  : size_t(channel + lane) * (k / 64) + (b0 + stripe) * 8 + z;
                if (six)
                    at = (idx & -group) * 3 + plane * group + (idx & (group - 1));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(
                                 smem(&s.sc[plane][stripe][lane])),
                             "l"(reinterpret_cast<const unsigned *>(sc) + at)
                             : "memory");
            }
        }
        stage_commit();
    };
    float acc[G][4], level[3][G][4];
    if (!tid) {
#pragma unroll
        for (int s = 0; s < S; s++)
            bar_init(&ready[s], 1);
        proxy_fence();
    }
#pragma unroll
    for (int s = 0; s < S - 1; s++)
        fetch(s);
#pragma unroll 1
    for (int u = 0; u < 8; u++) {
#pragma unroll
        for (int t = 0; t < 16; t++)
            acc[t / 4][t % 4] = 0;
#pragma unroll 1
        for (int v = 0; v < units; v++) {
            int unit = u * units + v;
            stage_wait<S - 2>();
            __syncthreads();
            fetch(unit + S - 1);
            bar_wait(&ready[unit % S], unit / S & 1);
            const MmaStage &s = stage[unit % S];
            int count = min(G, chain - v * G);
#pragma unroll
            for (int b = 0; b < G; b++) {
                if (b >= count)
                    break;
                uint4 a = s.x[slice / 2][b][slice % 2][lane];
                uint32_t sa = s.xs[slice / 2][b][slice % 2 * 16 + i + lane % 2 * 8];
                auto weight = reinterpret_cast<const uint32_t *>(s.w[b][first + i]);
                uint32_t w0 = weight[j], w1 = weight[j + 4], sw = s.sc[0][b][first + i];
                if (six) {
                    uint4 v = expand_scales(sw, s.sc[1][b][first + i], s.sc[2][b][first + i]);
                    sw = u < 4 ? (u & 2 ? v.z : v.x) : (u & 2 ? v.w : v.y);
                }
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float d[4];
                    block_product(d, a, w0, w1, sa & 255u << 8 * q, sw);
#pragma unroll
                    for (int t = 0; t < 4; t++)
                        acc[q][t] += d[t];
                }
            }
        }
        // Carry into the tree like a binary counter.
        int depth = u == 7 ? 3 : u % 4 == 3 ? 2 : u % 2;
#pragma unroll
        for (int d = 0; d < 3; d++) {
            bool add = d < depth, save = d == depth;
#pragma unroll
            for (int t = 0; t < 16; t++) {
                float &old = level[d][t / 4][t % 4], &sum = acc[t / 4][t % 4];
                if (add)
                    sum = old + sum;
                if (save)
                    old = sum;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
        // The last two levels, XOR distances 2 and 1.
        float even = acc[0][t] + acc[2][t], odd = acc[1][t] + acc[3][t];
        int row = token + slice * 16 + i + t / 2 * 8;
        if (row < rows)
            y[size_t(row) * n + channel + first + 2 * j + t % 2] = bf((even + odd) * g[0]);
    }
}
