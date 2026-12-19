// The BF16 projections use 16-row slices to avoid spilling registers.
PROJ(16, 1)
DP(16)

// Same quantization as pack_int. Interleave four 8-row fragments so each
// lane can fetch its four activation words and scales with vector loads.
extern "C" __global__ void pack_mma32(const bf *x, unsigned *dst, int n, float global) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float a = float(x[j]), mx = fabsf(a);
    for (int d = 8; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d, 16));
    float sc = float(__nv_fp8_e4m3(fmaxf(mx / (6.f * global), 1.f / 512.f)));
    unsigned word = unsigned(int(float(__nv_fp4_e2m1(a / (sc * global))) * 2.f)) & 255;
    word |= __shfl_down_sync(0xffffffff, word, 1) << 8;
    word |= __shfl_down_sync(0xffffffff, word, 2) << 16;
    int k = n / 32, row = j / k, group = (j % k) / 16;
    int slot = group * 8 + row % 8;
    if (!(j & 3))
        dst[(slot * 4 + (j / 4) % 4) * 4 + row / 8] = word;
    if (!(j & 15))
        reinterpret_cast<float *>(dst + n / 4)[slot * 4 + row / 8] = sc * .25f;
}

// Four warps compute 32 tokens x 8 channels from the original packed weights.
// Each integer MMA covers exactly one 16-element scale group. Keeping those
// groups separate until the FP32 accumulation preserves the DP4A result.
extern "C" __global__ void mma32(const int4 *__restrict__ x, const uint16_t *__restrict__ w,
                                 const __nv_fp8_e4m3 *__restrict__ sc, const float *g, int k,
                                 int n, bf *y) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int i = lane / 4, j = lane % 4;
    int stride = k / 16, channel = blockIdx.x * 8;
    const float4 *xs = reinterpret_cast<const float4 *>(x + 32 * stride);
    float acc[8][8] = {};
    // warp + 4*z is the lane that would accumulate this group in intdot.
    // The launcher requires a whole number of 32-group stripes.
#pragma unroll 1
    for (int base = warp; base < stride; base += 32) {
#pragma unroll
        for (int z = 0; z < 8; z++) {
            int p = base + 4 * z;
            int4 a = x[p * 32 + lane];
            float4 b = xs[p * 8 + i];
            float scales[4] = {b.x, b.y, b.z, b.w};
            int weight = unpack4(w[((channel + i) * stride + p) * 4 + j]);
            int l = (channel + j * 2) * stride + p;
            float sw[2] = {float(sc[l]), float(sc[l + stride])};
#pragma unroll
            for (int u = 0; u < 2; u++) {
                int dot[4];
                asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
                    : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                    : "r"(u ? a.z : a.x), "r"(u ? a.w : a.y), "r"(weight));
#pragma unroll
                for (int t = 0; t < 4; t++)
                    acc[z][4 * u + t] += float(dot[t]) * (scales[u * 2 + t / 2] * sw[t % 2]);
            }
        }
    }

    // Reproduce warp_sum's XOR distances 16, 8, 4 in registers, then 2, 1
    // across warps. Each lane holds four pairs of adjacent output channels.
    __shared__ float partial[4][8 * 32];
#pragma unroll
    for (int h = 0; h < 8; h++) {
#pragma unroll
        for (int d = 4; d; d >>= 1)
#pragma unroll
            for (int z = 0; z < d; z++)
                acc[z][h] += acc[z + d][h];
        partial[warp][h * 32 + lane] = acc[0][h];
    }
    __syncthreads();
    for (int q = threadIdx.x; q < 8 * 32; q += 128) {
        float even = partial[0][q] + partial[2][q];
        float odd = partial[1][q] + partial[3][q];
        int h = q / 32;
        y[(i + h / 2 * 8) * n + channel + 2 * j + h % 2] = bf((even + odd) * g[0]);
    }
}
