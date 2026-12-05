template<int Tokens>
__device__ void stage_qk(float4 (&dst)[Tokens][64],const float4 *qk,int first,int kh) {
    for(int i=threadIdx.x;i<Tokens*64;i+=blockDim.x){
        int t=i/64,part=i%64;
        const auto *p=qk+((first+t)*32+kh)*32+part%32+(part/32)*512;
        auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(&dst[t][part]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(p):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
template<int Lanes,int Tokens>
__global__ void rec_stage(const __nv_bfloat16 *__restrict__ x,const float4 *__restrict__ qk,
                          const float2 *__restrict__ gates,float4 *__restrict__ m,uint32_t rows,
                          __nv_bfloat16 *__restrict__ out) {
    constexpr int groups=32/Lanes;
    const int key=threadIdx.x%Lanes,vh=blockIdx.y,v=vh*128+(blockIdx.x*blockDim.x+threadIdx.x)/Lanes;
    __shared__ float4 cache[2][Tokens][64];
    stage_qk(cache[0],qk,0,vh/3);
    float4 state[groups];
#pragma unroll
    for(int j=0;j<groups;j++) state[j]=m[v*32+key+j*Lanes];
    for(int t=0;t<rows;t+=Tokens) {
        int tile=(t/Tokens)%2;
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(t+Tokens<rows) stage_qk(cache[tile^1],qk,t+Tokens,vh/3);
        float2 gs[Tokens];float vals[Tokens];
#pragma unroll
        for(int u=0;u<Tokens;++u) {
            gs[u]=gates[(t+u)*48+vh];vals[u]=float(x[(t+u)*10240+4096+v]);
        }
#pragma unroll
        for(int u=0;u<Tokens;++u) {
            float4 k[groups],q[groups];auto g=gs[u];
#pragma unroll
            for(int j=0;j<groups;j++){
                k[j]=cache[tile][u][32+key+j*Lanes];q[j]=cache[tile][u][key+j*Lanes];
                auto &s=state[j];s.x*=g.x;s.y*=g.x;s.z*=g.x;s.w*=g.x;
            }
            float r=(vals[u]-sub_dot<Lanes>(state,k))*g.y;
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
