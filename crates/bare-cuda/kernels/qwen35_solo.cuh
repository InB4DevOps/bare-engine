// Qwen3.8 two-pass SoloSpec. Null paths denotes a draft: all queries
// see the whole block, while GDN still follows its ordinary causal chain.
using SoloBF = __nv_bfloat16;

extern "C" __global__ void solo_short(const SoloBF* query, const __nv_fp8_e4m3* keys,
    const __nv_fp8_e4m3* values, const SoloBF* ks, const SoloBF* vs,
    unsigned prefix, const int* paths, float* partials) {
    const int* path = paths ? paths + blockIdx.x * 33 : nullptr;
    unsigned visible = prefix + (path ? path[0] + 1 : 32);
    if (visible > 256) return;
    int head = blockIdx.x * 24 + blockIdx.y, offset = blockIdx.y / 6 * 256;
    float* out = partials + head * 4 * 258;
    for (int i = 1; i < 4; ++i) {
        out[i * 258 + threadIdx.x] = 0;
        if (threadIdx.x == 0) {
            out[i * 258 + 256] = -INFINITY;
            out[i * 258 + 257] = 0;
        }
    }
    float scale = (__fdiv_rn(float(*ks), float(*vs)) * float(*vs)) / 16.f;
    attention_short(query + head * 256, keys + offset, values + offset,
                    visible, scale, out, prefix, path);
}

extern "C" __global__ void solo_long(const uint32_t* query, const uint2* keys,
    const uint2* values, const SoloBF* ks, unsigned prefix, const int* paths, float* partials) {
    const int* path = paths ? paths + blockIdx.x * 33 : nullptr;
    unsigned position = prefix + (path ? path[0] : 31);
    if (position < 256) return;
    flash_body<false, 4, false, FlashMode::Node>(query + blockIdx.x * 24 * 128, keys, values,
        ks, position, 1, partials + blockIdx.x * 24 * 4 * 258, blockIdx.y / 4, prefix, path);
}

extern "C" __global__ void solo_prefix(const uint32_t* query, const uint2* keys,
    const uint2* values, const SoloBF* ks, unsigned prefix, const int* paths, float* partials) {
    // All queries have the same four split boundaries for this launch.
    flash_body<false, 2, false, FlashMode::Prefix>(query, keys, values, ks,
        paths ? prefix : prefix + 31, 32, partials, blockIdx.y / 4, prefix);
}

// Specialize the common dense kernel above without path checks or address
// remapping. Here either paths is non-null (crossing) or skip > 0 (draft).
extern "C" __global__ void solo_prefix_mixed(const uint32_t* query, const uint2* keys,
    const uint2* values, const SoloBF* ks, unsigned prefix, const int* paths, float* partials,
    unsigned skip) {
    // At crossings, each half-grid owns only nodes at its split width.
    // Depth is not monotone in proposal order. Skip empty tiles collectively.
    unsigned position = prefix + (paths && blockIdx.y < 16 ? 0 : 31);
    const int* owners = gridDim.y == 32 ? paths : nullptr;
    if (owners) {
        unsigned row = (blockIdx.x * 32 + threadIdx.x % 32) / 6;
        if (!__syncthreads_or((prefix + owners[row * 33]) / 256 == position / 256)) return;
    }
    flash_body<false, 2, false, FlashMode::Prefix>(query, keys, values, ks,
        position, 32, partials, blockIdx.y / 4 % 4, prefix, owners, skip);
}

extern "C" __global__ void solo_tail(const uint32_t* query, const uint2* keys,
    const uint2* values, const SoloBF* ks, unsigned prefix, const int* paths, float* partials) {
    const int* path = paths ? paths + blockIdx.x * 33 : nullptr;
    unsigned position = prefix + (path ? path[0] : 31);
    flash_body<false, 4, false, FlashMode::Tail>(query + blockIdx.x * 24 * 128, keys, values,
        ks, position, 1, partials + blockIdx.x * 24 * 4 * 258, blockIdx.y, prefix, path);
}

// One CTA per 16x8 tile. All eight warps stage the next 512 BF16s of
// each input row while one warp consumes the current tile in K order.
extern "C" __global__ void solo_lora_down(const uint32_t* x, const uint32_t* w, SoloBF* out) {
    constexpr int stride = 6144 / 2;
    constexpr int words = 256;
    // Pad by four words so lane groups read different shared banks.
    alignas(16) __shared__ uint32_t tile[2][24][words + 4];
    const int row = blockIdx.x * 16, channel = blockIdx.y * 8;
    auto fetch = [&](int i) {
        for (int j = threadIdx.x; j < 24 * (words / 4); j += blockDim.x) {
            int r = j / (words / 4), col = j % (words / 4) * 4;
            auto src = (r < 16 ? x + (row + r) * stride : w + (channel + r - 16) * stride) + i + col;
            auto dst = &tile[(i / words) % 2][r][col];
            if (reinterpret_cast<uintptr_t>(src) % 16 == 0) {
                uint32_t addr = __cvta_generic_to_shared(dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
            } else {
                for (int k = 0; k < 4; ++k) dst[k] = src[k];
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fetch(0);
    int group = threadIdx.x / 4, sub = threadIdx.x % 4;
    float c[4] = {};
    for (int i = 0; i < stride; i += words) {
        if (i + words < stride) fetch(i + words);
        else asm volatile("cp.async.commit_group;" ::: "memory"); // empty final group
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (threadIdx.x < 32) {
            auto& current = tile[(i / words) % 2];
#pragma unroll
            for (int k = 0; k < words; k += 8) {
                int j = k + sub;
                auto a = current[group] + j, b = current[group + 8] + j, v = current[group + 16] + j;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(a[0]), "r"(b[0]), "r"(a[4]), "r"(b[4]), "r"(v[0]), "r"(v[4]));
            }
        }
        __syncthreads();
    }
    if (threadIdx.x >= 32) return;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out[(row + group + i / 2 * 8) * 128 + channel + sub * 2 + i % 2] = __float2bfloat16_rn(c[i]);
}

extern "C" __global__ void solo_add(SoloBF* branch, const SoloBF* update) {
    int i = blockIdx.x * 256 + threadIdx.x;
    branch[i] = __float2bfloat16_rn(float(branch[i]) + 2.f * float(update[i]));
}

// Neither pass modifies committed state. Keep just the raw inputs and
// prepared factors for replay of the consumed path, not 32 full snapshots.
namespace {
struct SoloDelta {
    SoloBF raw[32][conv_width], filtered[32][conv_width];
    float4 qk[32][2 * key_width / 4];
    float2 gates[32][value_heads];
};
__device__ int ancestor(const int* path, int depth) {
    return depth < 0 || !path ? depth : path[1 + depth];
}
}

extern "C" __global__ void solo_conv(const SoloBF* qkv, const SoloBF* weight,
    const SoloBF* history, const int* paths, SoloDelta* d) {
    int c = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    const int* path = paths ? paths + t * 33 : nullptr;
    auto x = [&](int i) {
        int j = ancestor(path, (path ? path[0] : t) + i - 3);
        return j < 0 ? history[(j + 3) * conv_width + c] : qkv[j * conv_width + c];
    };
    const auto* w = weight + 4*c;
    d->raw[t][c] = x(3);
    float sum = float(__hmul(x(0), w[0])) + float(__hmul(x(1), w[1]))
              + float(__hmul(x(2), w[2])) + float(__hmul(x(3), w[3]));
    d->filtered[t][c] = __float2bfloat16_rn(delta_div(sum, 1.f + __expf(-sum)));
}

namespace {
__device__ float4 solo_update(const SoloDelta* d, float4 s, int t, int v, int lane) {
    int vh = v / head_width;
    auto k = d->qk[t][key_width / 4 + vh / 3 * 32 + lane];
    auto gate = d->gates[t][vh];
    s.x *= gate.x; s.y *= gate.x; s.z *= gate.x; s.w *= gate.x;
    float value = float(d->filtered[t][2 * key_width + v]);
    float r = (value - delta_dot(s, k)) * gate.y;
    return make_float4(fmaf(k.x, r, s.x), fmaf(k.y, r, s.y), fmaf(k.z, r, s.z), fmaf(k.w, r, s.w));
}
}

namespace {
// Eight lanes share a row. Combine the old warp's XOR-16 and XOR-8
// partners locally, then finish the same reduction with three shuffles.
struct SoloRow {
    float4 part[4];

    __device__ float dot(const float4* vec) const {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = delta_dot_fragment(part[i], vec[i * 8]);
        float sum = (x[0] + x[2]) + (x[1] + x[3]);
#pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d, 8);
        return sum;
    }
};

template<bool Tree>
__device__ void solo_rows(const SoloDelta* __restrict__ d, const float4* __restrict__ matrix,
    const uchar4* __restrict__ order, SoloBF* __restrict__ out) {
    int lane = threadIdx.x % 8, v = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    int vh = v / head_width, col = vh / 3 * 32 + lane;
    // Keep the first two live slots in registers. Deeper branches use
    // per-thread scratch; Tree::recurrence_order bounds the slot at four.
    SoloRow first, second = {};
    __shared__ float4 deep[3][4][64];
#pragma unroll
    for (int j = 0; j < 4; ++j) first.part[j] = matrix[v * 32 + lane + j * 8];
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
        uchar4 step = Tree ? order[i] : make_uchar4(i, 0, 0, 0);
        int t = step.x;
        auto gate = d->gates[t][vh];
        auto q = d->qk[t] + col;
        auto k = q + key_width / 4;
        float value = float(d->filtered[t][2 * key_width + v]);
        SoloRow row;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 s = step.y == 1 ? second.part[j] : first.part[j];
            if (step.y >= 2) s = deep[step.y - 2][j][threadIdx.x];
            row.part[j] = make_float4(s.x * gate.x, s.y * gate.x, s.z * gate.x, s.w * gate.x);
        }
        float r = (value - row.dot(k)) * gate.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto a = k[j * 8];
            auto& s = row.part[j];
            s = make_float4(fmaf(a.x, r, s.x), fmaf(a.y, r, s.y),
                            fmaf(a.z, r, s.z), fmaf(a.w, r, s.w));
            if (step.z == 0) first.part[j] = s;
            if (step.z == 1) second.part[j] = s;
            if (step.z >= 2) deep[step.z - 2][j][threadIdx.x] = s;
        }
        float y = row.dot(q);
        if (!lane) out[t * value_width + v] = __float2bfloat16_rn(y);
    }
}
}

extern "C" __global__ void solo_draft_recur(const SoloDelta* d, const float4* matrix,
    SoloBF* out) {
    solo_rows<false>(d, matrix, nullptr, out);
}

extern "C" __global__ void solo_recur(const SoloDelta* d, const float4* matrix,
    const uchar4* order, SoloBF* out) {
    solo_rows<true>(d, matrix, order, out);
}

extern "C" __global__ void solo_commit(const SoloDelta* deltas, float4* matrices,
    SoloBF* histories, const int* path) {
    int layer = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    auto* d = deltas + layer;
    int count = path[0] + 1;
    if (i < conv_width) {
        auto* h = histories + layer * 3 * conv_width + i;
        for (int j = 0; j < 3; ++j) {
            int row = ancestor(path, count - 3 + j);
            h[j * conv_width] = row < 0 ? h[(3 + row) * conv_width] : d->raw[row][i];
        }
    }
    auto& dst = matrices[layer * value_width * 32 + i];
    float4 s = dst;
    for (int j = 1; j <= count; ++j) s = solo_update(d, s, path[j], i / 32, i % 32);
    dst = s;
}

extern "C" __global__ void solo_compact(uint4* kv, unsigned capacity, unsigned prefix, const int* path) {
    // A child's index exceeds its parent's; ascending copies cannot clobber future sources.
    auto* p = kv + (size_t(blockIdx.x) * capacity + prefix) * 64 + threadIdx.x;
    for (int j = 0; j <= path[0]; ++j) p[j * 64] = p[path[1 + j] * 64];
}

// Reduce 1024 sorted runs per draft row to 32, then one. Preserve the
// full-vocabulary log normalizer independently of truncation to 20 tokens.
namespace {
struct SoloTop {
    int ids[20];
    float lp[20], maximum, mass;
};
__device__ float solo_max(float x) {
    for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, i));
    return x;
}
}
extern "C" __global__ void solo_top(const float* logits, int vocab,
    const SoloTop* input, SoloTop* output) {
    int lane = threadIdx.x, row = blockIdx.y;
    int base = (row * gridDim.x + blockIdx.x) * 32 + lane;
    auto& dst = output[base / 32];
    float x[8], m = -INFINITY;
    if (!input) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int id = blockIdx.x * 256 + i * 32 + lane;
            x[i] = id < vocab && id != 248063 ? logits[row * vocab + id] : -INFINITY;
            m = fmaxf(m, x[i]);
        }
    } else {
        m = input[base].maximum;
    }
    float mx = solo_max(m), mass = 0;
    if (mx != -INFINITY) {
        if (input) mass = input[base].mass * expf(m - mx);
        else for (float v : x) mass += expf(v - mx);
    }
    // Keep the denominator relative to the maximum across all merge
    // stages. Adding log(mass) to a large maximum can erase the tail.
    mass = warp_sum(mass);
    if (!lane) {
        dst.maximum = mx;
        dst.mass = mass;
    }
    float log_mass = gridDim.x == 1 ? logf(mass) : 0.f;
    int next = 0;
    for (int k = 0; k < 20; ++k) {
        int index = 0;
        float best = -INFINITY;
        if (input) {
            best = input[base].lp[next];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (x[i] > best) { best = x[i]; index = i; }
            }
        }
        float winner = solo_max(best);
        int src = __ffs(__ballot_sync(0xffffffff, best == winner)) - 1;
        if (lane == src) {
            dst.ids[k] = input ? input[base].ids[next++] : blockIdx.x * 256 + index * 32 + lane;
            dst.lp[k] = gridDim.x == 1 ? (winner - mx) - log_mass : winner;
            if (!input) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (index == i) x[i] = -INFINITY;
            }
        }
    }
}

// Project only candidate embeddings (620 + root) rather than materializing
// two 248320 x 512 tables. Last 31 rows are draft LM-head inputs.
extern "C" __global__ void solo_gather(const SoloTop* top, int root, const SoloBF* embed,
    const SoloBF* hidden, SoloBF* norm) {
    int row = blockIdx.x, t = threadIdx.x;
    const auto* x = row >= 621 ? hidden + (row - 621) * 5120
        : embed + (row == 620 ? root : top[row / 20].ids[row % 20]) * 5120;
    float sum = 0;
    for (int i = t; i < 5120; i += 256) sum += float(x[i]) * float(x[i]);
    __shared__ float s[8];
    sum = warp_sum(sum);
    if (!(t % 32)) s[t / 32] = sum;
    __syncthreads();
    float inv = rsqrtf(warp_sum(t % 32 < 8 ? s[t % 32] : 0.f) / 5120.f + 1e-5f);
    for (int i = t; i < 5120; i += 256) norm[row * 5120 + i] = __float2bfloat16_rn(float(x[i]) * inv);
}

extern "C" __global__ void solo_ln(const SoloBF* raw, float* norm) {
    int row = blockIdx.x, t = threadIdx.x;
    float x = float(raw[row * 512 + t]);
    __shared__ float s[16];
    auto mean = [&](float v) {
        float sum = warp_sum(v);
        __syncthreads();
        if (!(t % 32)) s[t / 32] = sum;
        __syncthreads();
        return warp_sum(t % 32 < 16 ? s[t % 32] : 0.f) / 512.f;
    };
    x -= mean(x);
    norm[row * 512 + t] = x * rsqrtf(mean(x*x) + 1e-5f);
}

// LiteTree weights in native safetensor order, passed by address.
struct SoloHead {
    const float *mix, *latent, *hm, *bn, *eq, *g, *gh, *log_a, *b1, *w1, *b2, *w2, *rank;
};
extern "C" __global__ void solo_mix(SoloHead w, const float* hidden, float* mixed) {
    int row = blockIdx.y, col = blockIdx.x, lane = threadIdx.x;
    auto* a = col < 512 ? w.mix + col * 512 : w.hm + (col - 512) * 512;
    float acc = 0;
    for (int i = lane; i < 512; i += 32) acc += hidden[row * 512 + i] * a[i];
    acc = warp_sum(acc);
    if (!lane) mixed[row * 544 + col] = acc;
}

namespace {
__device__ int solo_rank(const SoloTop* top, int j, int token) {
    if (j >= 0 && j < 31)
        for (int k = 0; k < 20; ++k) if (top[j].ids[k] == token) return k;
    return 20;
}
}
extern "C" __global__ void solo_scores(SoloHead w, const SoloTop* top, int root,
    const float* norm, const SoloBF* child, const SoloBF* unary, const float* mixed,
    float* scores) {
    int j = blockIdx.y, slot = blockIdx.x, t = threadIdx.x;
    int lane = t % 32, warp = t / 32;
    bool has_parent = j && slot < 20;
    int parent = has_parent ? (j - 1) * 20 + slot : 620;
    int token = has_parent ? top[j-1].ids[slot] : root;
    float plp = has_parent ? top[j-1].lp[slot] : 0.f;
    __shared__ float act[512], q[512], logits[22], tail;
    __shared__ int pin;
    if (!warp) {
        // LiteTree's "none" feature needs the small residual even when
        // almost all probability mass lies in the top 20.
        float lp = lane < 20 ? top[j].lp[lane] : -INFINITY;
        float mx = solo_max(lp);
        float mass = logf(warp_sum(expf(lp - mx))) + mx;
        if (!lane) {
            tail = logf(fmaxf(-expm1f(fminf(mass, 0.f)), 1e-6f));
            pin = solo_rank(top, j, token);
        }
    }
    __syncthreads();
    auto* mix = mixed + j * 544;
    for (int h = t; h < 512; h += 256) {
        auto* a = w.w1 + h * 147;
        float v = w.b1[h] + a[41 + j] + a[72 + slot] + plp * a[93] + a[94 + pin] + tail * a[40];
        for (int i = 0; i < 20; ++i) {
            v += a[i] * top[j].lp[i];
            if (j) v += a[i + 20] * top[j-1].lp[i];
        }
        for (int i = 0; i < 32; ++i) v += a[115 + i] * mix[512 + i];
        act[h] = v / (1.f + expf(-v));
        int i = j * 512 + h;
        q[h] = norm[parent * 512 + h] * (w.g[i] + mix[h]) + w.gh[i] * norm[621 * 512 + i];
    }
    __syncthreads();
    for (int c = warp; c < 22; c += 8) {
        float acc = 0, bilinear = 0;
        int idx = j * 20 + c;
        for (int i = lane; i < 512; i += 32) {
            acc += act[i] * w.w2[c * 512 + i];
            if (c < 20) bilinear += q[i] * float(child[idx * 512 + i]);
        }
        acc = warp_sum(acc) + w.b2[c];
        bilinear = warp_sum(bilinear);
        if (!lane) {
            if (c < 20) {
                int id = top[j].ids[c];
                acc += w.latent[(j * 21 + slot) * 20 + c] + float(unary[idx])
                    + w.rank[solo_rank(top, j + 1, id)] + w.rank[21 + solo_rank(top, j - 1, id)]
                    + (id == token ? w.eq[j] : 0.f) + bilinear * 0.04419417382415922f;
            }
            logits[c] = acc;
        }
    }
    __syncthreads();
    if (!warp) {
        float z = lane < 20 ? logits[lane] + expf(w.log_a[j] + logits[21]) * top[j].lp[lane]
                : lane == 20 ? tail + w.bn[j] + logits[20] : -INFINITY;
        float mx = solo_max(z);
        float lse = mx + logf(warp_sum(expf(z - mx)));
        if (lane < 20) scores[(j * 21 + slot) * 20 + lane] = z - lse;
    }
}
