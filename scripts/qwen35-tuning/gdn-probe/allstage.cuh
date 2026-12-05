template<int Tokens,int Values>
struct TileAll {
    float4 qk[Tokens][64];
    float2 g[Tokens];
    __align__(16) __nv_bfloat16 v[Tokens][Values];
};
template<int Tokens,int Values>
__device__ void stage_all(TileAll<Tokens,Values> &dst,const float4 *qk,const float2 *gate,
                          const __nv_bfloat16 *x,int first,int vh,int v0){
    for (int i=threadIdx.x;i<Tokens*Values/8;i+=blockDim.x) {
        int t=i/(Values/8), v=i%(Values/8)*8;
        auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(&dst.v[t][v]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(x+(first+t)*10240+4096+v0+v):"memory");
    }
    if (threadIdx.x<Tokens) {
        auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(&dst.g[threadIdx.x]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"::"r"(addr),"l"(gate+(first+threadIdx.x)*48+vh):"memory");
    }
    stage_qk(dst.qk,qk,first,vh/3);
}
template<int Lanes,int Tokens,int Warps>
__global__ void rec_all(const __nv_bfloat16 *__restrict__ x,const float4 *__restrict__ qk,
                        const float2 *__restrict__ gates,float4 *__restrict__ m,uint32_t rows,
                        __nv_bfloat16 *__restrict__ out) {
    constexpr int groups=32/Lanes, values=32*Warps/Lanes;
    const int key=threadIdx.x%Lanes,vh=blockIdx.y,v0=vh*128+blockIdx.x*values,v=v0+threadIdx.x/Lanes;
    __shared__ TileAll<Tokens,values> cache[2]; stage_all(cache[0],qk,gates,x,0,vh,v0);
    float4 state[groups];
#pragma unroll
    for(int j=0;j<groups;j++) state[j]=m[v*32+key+j*Lanes];
    for(int t=0;t<rows;t+=Tokens) {
        int tile=(t/Tokens)%2;
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(t+Tokens<rows) stage_all(cache[tile^1],qk,gates,x,t+Tokens,vh,v0);
#pragma unroll
        for(int u=0;u<Tokens;++u) {
            float4 k[groups],q[groups];auto g=cache[tile].g[u];
#pragma unroll
            for(int j=0;j<groups;j++){
                k[j]=cache[tile].qk[u][32+key+j*Lanes];q[j]=cache[tile].qk[u][key+j*Lanes];
                auto &s=state[j];s.x*=g.x;s.y*=g.x;s.z*=g.x;s.w*=g.x;
            }
            float r=(float(cache[tile].v[u][threadIdx.x/Lanes])-sub_dot<Lanes>(state,k))*g.y;
#pragma unroll
            for(int j=0;j<groups;j++){
                auto &s=state[j];auto kj=k[j];
                s.x=fmaf(kj.x,r,s.x);s.y=fmaf(kj.y,r,s.y);s.z=fmaf(kj.z,r,s.z);s.w=fmaf(kj.w,r,s.w);
            }
            float y=sub_dot<Lanes>(state,q);
            if(key==0) out[(t+u)*6144+v]=__float2bfloat16_rn(y);
        }
    }
#pragma unroll
    for(int j=0;j<groups;j++) m[v*32+key+j*Lanes]=state[j];
}
