extern "C" __global__ void vec_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

extern "C" __global__ void mem_copy_u64(
    const unsigned long long* __restrict__ src,
    unsigned long long* __restrict__ dst,
    unsigned long long n
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}
