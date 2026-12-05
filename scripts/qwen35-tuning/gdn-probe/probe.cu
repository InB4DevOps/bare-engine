#include "qwen35.cu"
#include <algorithm>
#include <cstdio>
#include <vector>
#define OK(expr) do { auto err = (expr); if (err != cudaSuccess) {fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(err)); exit(1);} } while(0)
template<class T> T *allocate(size_t n) { T *p; OK(cudaMalloc(&p, sizeof(T)*n)); return p; }
template<class T> __global__ void init(T *p, int n, int seed, float scale, float bias) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        unsigned v = i + seed; v ^= v >> 16; v *= 0x7feb352d; v ^= v >> 15; v *= 0x846ca68b; v ^= v >> 16;
        p[i] = T((int(v & 65535) - 32768) * (scale/32768.f) + bias);
    }
}
template<class T> void fill(T *p,int n,int seed,float scale=1.f,float bias=0.f) {
    init<<<(n+255)/256,256>>>(p,n,seed,scale,bias);
}
template<class T> std::vector<T> host(T *p,size_t n) {
    std::vector<T> v(n); OK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return v;
}
template<class Fn> void timeit(const char *name,Fn fn){
    cudaEvent_t a,b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); std::vector<float> ms;
    for(int r=0;r<6;r++) { OK(cudaEventRecord(a)); for(int i=0;i<8;i++) fn(); OK(cudaEventRecord(b)); OK(cudaEventSynchronize(b)); float m;OK(cudaEventElapsedTime(&m,a,b));if(r) ms.push_back(m/8);}
    std::sort(ms.begin(),ms.end()); printf("%s %.5f ms\n",name,ms[2]); fflush(stdout);
    OK(cudaEventDestroy(a)); OK(cudaEventDestroy(b));
}
template<int T,int C>
__global__ void testab(const __nv_bfloat16 *x,const __nv_bfloat16 *wa,const __nv_bfloat16 *wb,__nv_bfloat16 *a,__nv_bfloat16 *b) {
    delta_ab_tile<T,C>(x,wa,wb,a,b);
}
void ab() {
    constexpr int n=512;
    auto x=allocate<__nv_bfloat16>(n*5120),w=allocate<__nv_bfloat16>(96*5120),o=allocate<__nv_bfloat16>(96*n);
    fill(x,n*5120,12);fill(w,96*5120,117);
    auto baseline=[&]{qwen35_delta_ab<<<dim3(n,12),256>>>(x,w,w+48*5120,o,o+n*48);};
    baseline(); auto ref=host((uint16_t*)o,96*n);timeit("baseline",baseline);
#define AB(T,C,W) { auto fn=[&]{testab<T,C><<<dim3(n/T,96/(C*W)),32*W>>>(x,w,w+48*5120,o,o+n*48);}; fn(); if(host((uint16_t*)o,96*n)!=ref){fprintf(stderr,"AB mismatch\n");exit(2);} timeit("AB " #T "x" #C " W" #W,fn);}
#ifdef ABWIDE
    AB(8,4,4) AB(8,8,2) AB(8,8,4) AB(16,4,2) AB(16,4,4) AB(16,8,2) AB(16,8,4) AB(8,6,4) AB(16,6,4) AB(8,12,2) AB(8,16,2)
#else
    AB(2,2,4) AB(4,4,4) AB(8,4,4) AB(4,8,2) AB(8,2,4) AB(2,8,4) AB(4,2,4) AB(4,4,1) AB(8,4,1)
#endif
}
#ifdef RECUR
#include "recprobe.cuh"
#endif
int main(){
#ifdef RECUR
    recur();
#else
    ab();
#endif
}
