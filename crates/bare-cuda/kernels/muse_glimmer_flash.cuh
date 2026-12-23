// Causal attention over the two grouped KV heads, each shared by 16 queries.
//
// gqa_*: EXACT matches att() in muse_glimmer_decode.cuh bit for bit. Each warp
// shares KV loads across eight or four query heads.
// flash_*: Tensor Core attention for FAST prefill. It sums in another order.
//
// Both read BF16 KV, or the checkpoint's optional NVFP4 KV format: E2M1 values
// with one E4M3 scale per 16 channels and no global scale.

// [slot][KV head][128] BF16.
struct BfKv {
    static constexpr bool asyncable = true;
    __device__ __forceinline__ static void load(const void *p, int, int slot, int head, int lane,
                                                float (&x)[4]) {
        auto row = static_cast<const bf *>(p) + size_t(slot) * 256 + head * 128 + lane;
#pragma unroll
        for (int i = 0; i < 4; i++)
            x[i] = float(row[i * 32]);
    }
    // Eight consecutive channels as BF16.
    __device__ __forceinline__ static uint4 load8(const void *p, int, int slot, int head,
                                                  int chunk) {
        return static_cast<const uint4 *>(p)[(size_t(slot) * 2 + head) * 16 + chunk];
    }
};

// [slot][KV head][64 bytes of nibbles], then [slot][KV head][8 scales].
struct FpKv {
    static constexpr bool asyncable = false;
    __device__ __forceinline__ static void load(const void *p, int capacity, int slot, int head,
                                                int lane, float (&x)[4]) {
        auto nibbles = static_cast<const uint8_t *>(p) + (size_t(slot) * 2 + head) * 64;
        auto scales = static_cast<const uint8_t *>(p) + size_t(capacity) * 128 +
                      (size_t(slot) * 2 + head) * 8;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned v = nibbles[lane / 2 + i * 16] >> lane % 2 * 4;
            // E2M1's fields read as an FP32 exponent and top mantissa bit.
            float e2m1 = __uint_as_float((v & 7) << 22 | (v & 8) << 28) * 0x1p126f;
            x[i] = e2m1 * scale_e4m3(scales[lane / 16 + i * 2]);
        }
    }
    __device__ __forceinline__ static uint4 load8(const void *p, int capacity, int slot, int head,
                                                  int chunk) {
        size_t row = size_t(slot) * 2 + head;
        unsigned v = reinterpret_cast<const unsigned *>(p)[row * 16 + chunk], a[4];
        float scale = scale_e4m3(
            static_cast<const uint8_t *>(p)[size_t(capacity) * 128 + row * 8 + chunk / 2]);
        unpack_fp4(v, a[0], a[1]);
        unpack_fp4(v >> 16, a[2], a[3]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned lo = __float_as_uint(__uint_as_float(a[i] << 16) * scale);
            unsigned hi = __float_as_uint(__uint_as_float(a[i] & 0xffff0000) * scale);
            a[i] = __byte_perm(lo, hi, 0x7632);
        }
        return make_uint4(a[0], a[1], a[2], a[3]);
    }
};

// Quantize rows [rows][2][128] post-norm K or V into the ring at `pos`, or at
// the position of a device tile.
extern "C" __global__ void pack_kv(const bf *x, uint8_t *out, const Step *st, int pos,
                                   int capacity) {
    int row = blockIdx.x, d = threadIdx.x, i = row * 256 + d;
    if (st)
        pos = st->pos;
    float a = float(x[i]), mx = fabsf(a);
    for (int s = 8; s; s >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, s, 16));
    size_t slot = (size_t(pos) + row) % capacity;
    __nv_fp8_e4m3 code = __nv_fp8_e4m3(fmaxf(mx / 6.f, 1.f / 512.f));
    unsigned bits = __nv_fp4_e2m1(a / float(code)).__x & 15;
    bits |= __shfl_down_sync(0xffffffff, bits, 1) << 4;
    if (!(d & 1))
        out[slot * 128 + d / 2] = bits;
    if (!(d & 15))
        out[size_t(capacity) * 128 + slot * 16 + d / 16] = code.__x;
}

struct AttArgs {
    const bf *q;
    const void *keys, *values;
    const bf *gate;
    bf *out;
    float *partials;
    const Step *step; // Device tile with speculative siblings. Null: causal rows at `pos`.
    int pos, capacity, window;
};

// One of att()'s eight interleaved key streams for HEADS query heads.
// HEADS x U scores reduce together, then every lane replays the updates.
template <class Kv, int HEADS, int U, bool Tree = false>
__device__ __forceinline__ void gqa_stream(const AttArgs &p, int row, int kv, int first,
                                           int stream, float &mx, float &den,
                                           float (&acc)[HEADS][4], int rows = 0) {
    static_assert(HEADS * U == 32);
    int lane = threadIdx.x % 32, u0 = lane % U;
    const Step *st = p.step;
    int pos = st ? st->pos : p.pos, end = pos + (st ? st->depth[row] : row) + 1;
    int start = p.window ? max(0, end - p.window) : 0;
    float query[HEADS][4];
#pragma unroll
    for (int h = 0; h < HEADS; h++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            query[h][i] = float(p.q[(row * 32 + kv * 16 + first + h) * 128 + lane + i * 32]);
            acc[h][i] = 0;
        }
    mx = -INFINITY;
    den = 0;
    // A tree CTA walks one physical residue class across six rows. Rotate
    // partial indices on output, so each row still merges relative to start.
    int begin = start, limit = end;
    if constexpr (Tree) {
        begin = p.window ? max(0, pos + 1 - p.window) : 0;
        limit = pos + rows;
    }
    int base = (begin + stream) % p.capacity;
    // Ping-pong the history so the next load can overlap this tile's math.
    __shared__ float history[2][2][U][4][32];
    int index = threadIdx.x / 32;
    auto stage = [&](int bank, int t, int slot) {
        if (index >= U)
            return;
        slot += index * 8;
        if (slot >= p.capacity)
            slot -= p.capacity;
#pragma unroll
        for (int plane = 0; plane < 2; plane++) {
            float x[4] = {};
            if (t + index * 8 < (st ? pos : limit))
                Kv::load(plane ? p.values : p.keys, p.capacity, slot, kv, lane, x);
#pragma unroll
            for (int i = 0; i < 4; i++)
                history[bank][plane][index][i][lane] = x[i];
        }
    };
    int bank = 0;
    if constexpr (Tree)
        stage(bank, begin + stream, base);
#pragma unroll 1
    for (int t = begin + stream; t < limit; t += 8 * U) {
        float score[32], v[U][4];
        auto &tile = history[bank];
        if constexpr (Tree) {
            __syncthreads();
            bank ^= 1;
            int next = base + 8 * U;
            if (next >= p.capacity)
                next -= p.capacity;
            stage(bank, t + 8 * U, next);
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            float k[4];
            if constexpr (Tree) {
                int key = t + u * 8;
                if (st && key >= pos && key < end) {
                    // Only the speculative suffix has row-specific slots.
                    int slot = (pos + st->anc[row][key - pos]) % p.capacity;
                    Kv::load(p.keys, p.capacity, slot, kv, lane, k);
                    Kv::load(p.values, p.capacity, slot, kv, lane, v[u]);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        k[i] = tile[0][u][i][lane];
                        v[u][i] = tile[1][u][i][lane];
                    }
                }
            } else {
                int slot = base + u * 8, key = t + u * 8;
                if (slot >= p.capacity)
                    slot -= p.capacity;
                if (key >= end)
                    slot = 0;
                else if (st && key >= pos)
                    slot = (pos + st->anc[row][key - pos]) % p.capacity;
                Kv::load(p.keys, p.capacity, slot, kv, lane, k);
                Kv::load(p.values, p.capacity, slot, kv, lane, v[u]);
            }
#pragma unroll
            for (int h = 0; h < HEADS; h++) {
                float dot = query[h][0] * k[0];
#pragma unroll
                for (int i = 1; i < 4; i++)
                    dot = __fmaf_rn(query[h][i], k[i], dot);
                score[h * U + u] = dot;
            }
        }
        // Lane h * U + u now owns one score. Its running maximum is a prefix.
        float s = warp_sum32(score) * 0.08838834765f;
        bool live = (!Tree || t + u0 * 8 >= start) && t + u0 * 8 < end;
        float next = fmaxf(mx, live ? s : -INFINITY);
#pragma unroll
        for (int d = 1; d < U; d *= 2) {
            float left = __shfl_sync(0xffffffff, next, (lane & ~(d - 1)) - 1);
            if (u0 & d)
                next = fmaxf(next, left);
        }
        float prev = __shfl_sync(0xffffffff, next, lane - 1);
        if (!u0)
            prev = mx;
        float alpha = live ? expf(prev - next) : 1.f, beta = live ? expf(s - next) : 0.f;
        mx = __shfl_sync(0xffffffff, next, lane | (U - 1));
#pragma unroll
        for (int u = 0; u < U; u++) {
            float a = __shfl_sync(0xffffffff, alpha, lane / U * U + u);
            float b = __shfl_sync(0xffffffff, beta, lane / U * U + u);
            den = __fmaf_rn(den, a, b);
        }
#pragma unroll
        for (int h = 0; h < HEADS; h++)
#pragma unroll
            for (int u = 0; u < U; u++) {
                float a = __shfl_sync(0xffffffff, alpha, h * U + u);
                float b = __shfl_sync(0xffffffff, beta, h * U + u);
#pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[h][i] = __fmaf_rn(a, acc[h][i], b * v[u][i]);
            }
        base += 8 * U;
        if (base >= p.capacity)
            base -= p.capacity;
    }
}

// att()'s final reduction over streams, and the sigmoid gate.
template <int UNROLL = 1>
__device__ __forceinline__ bf gqa_merge(const float *maxima, const float *sums, const float *acc,
                                        int stride, int count, float gate) {
    float top = maxima[0], sum = 0, val = 0;
#pragma unroll UNROLL
    for (int w = 1; w < count; w++)
        top = fmaxf(top, maxima[w * stride]);
#pragma unroll UNROLL
    for (int w = 0; w < count; w++) {
        float factor = expf(maxima[w * stride] - top);
        sum += factor * sums[w * stride];
        val += factor * acc[w * stride];
    }
    return bf(val / sum) * bf(1.f / (1.f + expf(-gate)));
}

// One block per token and KV head: eight streams x two sets of eight queries.
template <class Kv> __device__ __forceinline__ void gqa_prefill(const AttArgs &p) {
    auto &partial = *reinterpret_cast<float(*)[8][16][130]>(storage);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, kv = blockIdx.x, row = blockIdx.y;
    int stream = warp % 8, first = warp / 8 * 8;
    float mx, den, acc[8][4];
    gqa_stream<Kv, 8, 4>(p, row, kv, first, stream, mx, den, acc);
    if (lane % 4 == 0) {
        partial[stream][first + lane / 4][128] = mx;
        partial[stream][first + lane / 4][129] = den;
    }
#pragma unroll
    for (int h = 0; h < 8; h++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            partial[stream][first + h][lane + i * 32] = acc[h][i];
    __syncthreads();
#pragma unroll 1
    for (int i = threadIdx.x; i < 16 * 128; i += 512) {
        const float *f = partial[0][i / 128];
        int j = (row * 32 + kv * 16) * 128 + i;
        p.out[j] = gqa_merge(f + 128, f + 129, f + i % 128, 16 * 130, 8, float(p.gate[j]));
    }
}

// Split-K decode: one block per token, KV head and stream. Partials are
// [row][KV head][query][stream][130]. On full verification tiles, share KV
// across twice as many queries per warp, keeping each stream's key order.
template <class Kv, int HEADS, bool Tree = false> __device__ __forceinline__ void gqa_split(const AttArgs &p, int rows = 0) {
    constexpr int U = 32 / HEADS;
    int lane = threadIdx.x % 32, first = threadIdx.x / 32 % (16 / HEADS) * HEADS;
    int kv = blockIdx.x / 8, stream = blockIdx.x % 8, row = blockIdx.y;
    bool valid = true;
    if constexpr (Tree) {
        row = blockIdx.y * 6 + threadIdx.x / 64;
        valid = row < rows;
        row = min(row, rows - 1); // Tail warps must participate in both barriers.
    }
    float mx, den, acc[HEADS][4];
    // Tiny histories cost less to read directly. Select on device because a
    // captured graph crosses this boundary without a new launch configuration.
    bool share = Tree && (p.step ? p.step->pos : p.pos) > 160;
    if (share)
        gqa_stream<Kv, HEADS, U, Tree>(p, row, kv, first, stream, mx, den, acc, rows);
    else
        gqa_stream<Kv, HEADS, U>(p, row, kv, first, stream, mx, den, acc);
    if (!valid)
        return;
    if (share) {
        int pos = p.step ? p.step->pos : p.pos;
        int depth = p.step ? p.step->depth[row] : row;
        int begin = p.window ? max(0, pos + 1 - p.window) : 0;
        int start = p.window ? max(0, pos + depth + 1 - p.window) : 0;
        stream = (stream + begin - start) & 7;
    }
    float *out = p.partials + (((row * 2 + kv) * 16 + first) * 8 + stream) * 130;
    if (lane % U == 0) {
        out[lane / U * 8 * 130 + 128] = mx;
        out[lane / U * 8 * 130 + 129] = den;
    }
#pragma unroll
    for (int h = 0; h < HEADS; h++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            out[h * 8 * 130 + lane + i * 32] = acc[h][i];
}

extern "C" __global__ __launch_bounds__(384) void gqa_tree_bf16(const __grid_constant__ AttArgs p,
                                                                int rows) {
    gqa_split<BfKv, 8, true>(p, rows);
}
extern "C" __global__ __launch_bounds__(384) void gqa_tree_nvfp4(const __grid_constant__ AttArgs p,
                                                                 int rows) {
    gqa_split<FpKv, 8, true>(p, rows);
}
extern "C" __global__ __launch_bounds__(512) void gqa_prefill_bf16(const __grid_constant__ AttArgs p) {
    gqa_prefill<BfKv>(p);
}
extern "C" __global__ __launch_bounds__(512) void gqa_prefill_nvfp4(const __grid_constant__ AttArgs p) {
    gqa_prefill<FpKv>(p);
}
extern "C" __global__ __launch_bounds__(128) void gqa_split_bf16(const __grid_constant__ AttArgs p) {
    gqa_split<BfKv, 4>(p);
}
extern "C" __global__ __launch_bounds__(128) void gqa_split_nvfp4(const __grid_constant__ AttArgs p) {
    gqa_split<FpKv, 4>(p);
}
extern "C" __global__ __launch_bounds__(64) void gqa_split16_bf16(const __grid_constant__ AttArgs p) {
    gqa_split<BfKv, 8>(p);
}
extern "C" __global__ __launch_bounds__(64) void gqa_split16_nvfp4(const __grid_constant__ AttArgs p) {
    gqa_split<FpKv, 8>(p);
}

// Combine [row][query][split][130] partials. One block per four queries.
extern "C" __global__ void att_merge(const float *partials, const bf *gate, bf *out, int splits) {
    size_t i = size_t(blockIdx.y) * 4096 + blockIdx.x * 512 + threadIdx.x;
    const float *f = partials + i / 128 * splits * 130;
    if (splits == 8 && gridDim.y == 16)
        out[i] = gqa_merge<8>(f + 128, f + 129, f + i % 128, 130, 8, float(gate[i]));
    else
        out[i] = gqa_merge(f + 128, f + 129, f + i % 128, 130, splits, float(gate[i]));
}

__device__ __forceinline__ uint32_t bf_pair(float a, float b) {
    return __bfloat16_as_ushort(bf(a)) | uint32_t(__bfloat16_as_ushort(bf(b))) << 16;
}
__device__ __forceinline__ void load2_trans(uint32_t (&b)[2], const uint4 *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(smem(p))
                 : "memory");
}

// Keep the Step representation out of the stripe scheduler.
__device__ __forceinline__ int flash_ancestor(const Step *st, int row, int depth) {
    return st->anc[row][depth];
}

// Two key stripes, then the speculative rows of a tree.
template <int TreeRows> struct FlashStage {
    uint4 sk[2][32][16], sv[2][32][16], tk[TreeRows][16], tv[TreeRows][16];
};

// Each CTA covers one KV head. Prefill takes contiguous stripes and FAST
// verification interleaves them. Each warp owns one token, so its causal and sliding limits are uniform.
// Scores and softmax are FP32. Probabilities enter the value MMA as two BF16
// terms, which keeps 16 significant bits.
template <class Kv, bool Tree = false, int Warps = 8, int TreeRows = 1>
__device__ __forceinline__ void flash_prefill(const AttArgs &p, int rows, int splits,
                                              FlashStage<TreeRows> &stage) {
    using mg_fast::load2;
    using mg_fast::mma_bf16;
    auto &sk = stage.sk, &sv = stage.sv;
    auto &tk = stage.tk, &tv = stage.tv;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32, group = lane / 4, sub = lane % 4;
    const int kv = blockIdx.x % 2, split = blockIdx.x / 2, first = blockIdx.y * Warps;
    const int row = first + warp, last = min(first + Warps, rows);
    const bool active = row < rows;
    const Step *st = Tree ? p.step : nullptr;
    const int pos = st ? st->pos : p.pos;
    const int depth = st ? st->depth[active ? row : 0] : row;
    auto begin = [&](int r) { return p.window ? max(0, pos + r + 1 - p.window) : 0; };
    const int lo = begin(depth), hi = pos + depth + 1;
    const int s0 = begin(st ? 0 : first) / 32;
    const int s1 = (pos + (st ? rows : last) + 31) / 32;
    // The logical stripe number fixes the split, independent of CTA bounds.
    const int stride = Tree ? splits : 1;
    const int from = Tree ? s0 + (split + splits - s0 % splits) % splits
                          : s0 + int(int64_t(s1 - s0) * split / splits);
    const int to = Tree ? s1 : s0 + int(int64_t(s1 - s0) * (split + 1) / splits);
    // Only boundary CTAs need the speculative slots. Each warp gathers its
    // own path via the ldmatrix row addresses, preserving logical columns.
    const int final_stripe = to - 1 - (to - 1 - from) % stride;
    if (st && from < to && final_stripe >= pos / 32) {
        int c = t % 16;
        for (int r = t / 16; r < rows; r += Warps * 2) {
            int slot = (pos + r) % p.capacity;
            tk[r][c ^ (r % 8)] = Kv::load8(p.keys, p.capacity, slot, kv, c);
            tv[r][c ^ (r % 8)] = Kv::load8(p.values, p.capacity, slot, kv, c);
        }
    }
    uint32_t q[8][4];
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            auto src = reinterpret_cast<const uint32_t *>(
                p.q + ((active ? row : 0) * 32 + kv * 16 + group + r * 8) * 128 + d * 16);
            q[d][r] = src[sub];
            q[d][r + 2] = src[sub + 4];
        }
    float mx[2] = {-INFINITY, -INFINITY}, den[2] = {}, acc[16][4] = {};
    constexpr int Loads = 16 / Warps;
    uint4 nk[Loads], nv[Loads];
    auto load = [&](int stripe) {
#pragma unroll
        for (int i = 0; i < Loads; i++) {
            int key = stripe * 32 + t / 16 + i * (Warps * 2), chunk = t % 16;
            int slot = key < pos + rows ? key % p.capacity : 0;
            if (st && key >= pos) {
                nk[i] = nv[i] = make_uint4(0, 0, 0, 0);
                continue;
            }
            nk[i] = Kv::load8(p.keys, p.capacity, slot, kv, chunk);
            nv[i] = Kv::load8(p.values, p.capacity, slot, kv, chunk);
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < Loads; i++) {
            int r = t / 16 + i * (Warps * 2), chunk = t % 16 ^ r % 8;
            sk[buf][r][chunk] = nk[i];
            sv[buf][r][chunk] = nv[i];
        }
    };
    // BF16 KV only: copy straight into the swizzled stage, so the next
    // stripe's loads run while the current stripe is multiplied.
    auto issue = [&](int stripe, int buf) {
#pragma unroll
        for (int i = 0; i < Loads; i++) {
            int key = stripe * 32 + t / 16 + i * (Warps * 2), r = t / 16 + i * (Warps * 2);
            int slot = key < pos + rows ? key % p.capacity : 0;
            int chunk = t % 16;
            stage16(&sk[buf][r][chunk ^ r % 8],
                    &reinterpret_cast<const uint4 *>(p.keys)[(size_t(slot) * 2 + kv) * 16 + chunk]);
            stage16(&sv[buf][r][chunk ^ r % 8],
                    &reinterpret_cast<const uint4 *>(p.values)[(size_t(slot) * 2 + kv) * 16 + chunk]);
        }
        stage_commit();
    };
    if constexpr (Kv::asyncable && !Tree) {
        if (from < to)
            issue(from, 0);
    } else if (from < to) {
        load(from);
        store(0);
    }
#pragma unroll 1
    for (int stripe = from, buf = 0; stripe < to; stripe += stride, buf ^= 1) {
        const int key = stripe * 32;
        if constexpr (Kv::asyncable && !Tree) {
            if (stripe + stride < to)
                issue(stripe + stride, buf ^ 1);
            if (stripe + stride < to)
                stage_wait<1>();
            else
                stage_wait<0>();
            __syncthreads();
        } else {
            if (stripe + stride < to)
                load(stripe + stride);
            __syncthreads();
            if (stripe + stride < to)
                store(buf ^ 1);
        }
        if (active && key < hi && key + 32 > lo) {
        auto address = [&](int offset) {
            int at = key + offset;
            return st && at >= pos && at < hi ? 32 + flash_ancestor(st, row, at - pos) : offset;
        };
        int kr[4], vr[2];
#pragma unroll
        for (int n = 0; n < 4; n++)
            kr[n] = address(n * 8 + lane % 8);
#pragma unroll
        for (int k = 0; k < 2; k++)
            vr[k] = address(k * 16 + lane % 16);
        float s[4][4] = {};
#pragma unroll
        for (int d = 0; d < 8; d++)
#pragma unroll
            for (int n = 0; n < 4; n++) {
                uint32_t b[2];
                int r = kr[n];
                auto src = r < 32 ? sk[buf][r] : tk[r - 32];
                load2(b, src + ((2 * d + lane / 8 % 2) ^ (r % 8)));
                mma_bf16(s[n], q[d], b[0], b[1]);
            }
        uint32_t high[4][2], low[4][2];
        float old[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float m = mx[r];
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int at = key + n * 8 + sub * 2 + j;
                    float &x = s[n][r * 2 + j];
                    x = at >= lo && at < hi ? x * 0.08838834765f : -INFINITY;
                    m = fmaxf(m, x);
                }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            old[r] = expf(mx[r] - m);
            mx[r] = m;
            float sum = 0;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                float a = expf(s[n][r * 2] - m), b = expf(s[n][r * 2 + 1] - m);
                sum += a + b;
                high[n][r] = bf_pair(a, b);
                low[n][r] = bf_pair(a - float(bf(a)), b - float(bf(b)));
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            den[r] = den[r] * old[r] + sum;
        }
#pragma unroll
        for (int c = 0; c < 16; c++) {
            float tile[4] = {};
#pragma unroll
            for (int k = 0; k < 2; k++) {
                uint32_t b[2];
                int r = vr[k];
                auto src = r < 32 ? sv[buf][r] : tv[r - 32];
                load2_trans(b, src + (c ^ (r % 8)));
                uint32_t h[4] = {high[2 * k][0], high[2 * k][1], high[2 * k + 1][0],
                                 high[2 * k + 1][1]};
                uint32_t l[4] = {low[2 * k][0], low[2 * k][1], low[2 * k + 1][0],
                                 low[2 * k + 1][1]};
                mma_bf16(tile, l, b[0], b[1]);
                mma_bf16(tile, h, b[0], b[1]);
            }
#pragma unroll
            for (int j = 0; j < 4; j++)
                acc[c][j] = acc[c][j] * old[j / 2] + tile[j];
        }
        }
        // All warps must finish reading a stage before the next issue
        // overwrites it (the async path issues before the wait).
        __syncthreads();
    }
    if (!active)
        return;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        size_t query = size_t(row) * 32 + kv * 16 + group + r * 8;
        float *out = p.partials + (query * splits + split) * 130;
        if (!sub) {
            out[128] = mx[r];
            out[129] = den[r];
        }
#pragma unroll
        for (int c = 0; c < 16; c++) {
            out[c * 8 + sub * 2] = acc[c][r * 2];
            out[c * 8 + sub * 2 + 1] = acc[c][r * 2 + 1];
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void flash_prefill_bf16(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    __shared__ FlashStage<1> stage;
    flash_prefill<BfKv>(p, rows, splits, stage);
}
extern "C" __global__ __launch_bounds__(256) void flash_prefill_nvfp4(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    __shared__ FlashStage<1> stage;
    flash_prefill<FpKv>(p, rows, splits, stage);
}
// Four warps per CTA: more CTAs per ring chunk, so a second CTA can run
// while the first waits on its stripe loads. Same math and partials.
extern "C" __global__ __launch_bounds__(128) void flash_prefill4_bf16(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    __shared__ FlashStage<1> stage;
    flash_prefill<BfKv, false, 4>(p, rows, splits, stage);
}
extern "C" __global__ __launch_bounds__(128) void flash_prefill4_nvfp4(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    __shared__ FlashStage<1> stage;
    flash_prefill<FpKv, false, 4>(p, rows, splits, stage);
}
// Up to 16 rows. The small stage keeps several blocks on each SM.
extern "C" __global__ __launch_bounds__(128) void flash_tree4_bf16(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    __shared__ FlashStage<16> stage;
    flash_prefill<BfKv, true, 4>(p, rows, splits, stage);
}
extern "C" __global__ __launch_bounds__(128) void flash_tree4_nvfp4(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    __shared__ FlashStage<16> stage;
    flash_prefill<FpKv, true, 4>(p, rows, splits, stage);
}
// Up to STEP_ROWS rows, whose stage exceeds the static shared memory limit.
extern "C" __global__ __launch_bounds__(256) void flash_tree_bf16(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    flash_prefill<BfKv, true>(p, rows, splits,
                              *reinterpret_cast<FlashStage<STEP_ROWS> *>(storage));
}
extern "C" __global__ __launch_bounds__(256) void flash_tree_nvfp4(
    const __grid_constant__ AttArgs p, int rows, int splits) {
    flash_prefill<FpKv, true>(p, rows, splits,
                              *reinterpret_cast<FlashStage<STEP_ROWS> *>(storage));
}

// Unroll the fixed FAST split reduction at every width, including one row.
extern "C" __global__ void flash_tree_merge(const float *partials, const bf *gate, bf *out) {
    size_t i = size_t(blockIdx.y) * 4096 + blockIdx.x * 256 + threadIdx.x;
    const float *f = partials + i / 128 * 6 * 130;
    out[i] = gqa_merge<6>(f + 128, f + 129, f + i % 128, 130, 6, float(gate[i]));
}
