// A lane holds the fragments which would be partners at the first (largest
// distance) butterfly steps. The remaining steps stay within the subwarp.
template<int Lanes>
__device__ float sub_dot(const float4 (&s)[32/Lanes], const float4 (&k)[32/Lanes]) {
    float d[32/Lanes];
#pragma unroll
    for (int j=0;j<32/Lanes;++j) {
        float u=fmaf(s[j].x,k[j].x,s[j].y*k[j].y);
        d[j]=fmaf(s[j].w,k[j].w,fmaf(s[j].z,k[j].z,u));
    }
#pragma unroll
    for (int stride=16/Lanes;stride;stride/=2) {
#pragma unroll
        for(int j=0;j<stride;j++) d[j]+=d[j+stride];
    }
    float y=d[0];
#pragma unroll
    for(int stride=Lanes/2;stride;stride/=2) y+=__shfl_xor_sync(0xffffffff,y,stride);
    return y;
}
template<int Lanes,int Tokens>
__global__ void rec_sub(const __nv_bfloat16 *__restrict__ x,const float4 *__restrict__ qk,
                        const float2 *__restrict__ gates,float4 *__restrict__ m,uint32_t rows,
                        __nv_bfloat16 *__restrict__ out) {
    constexpr int groups=32/Lanes;
    const int key=threadIdx.x%Lanes,vh=blockIdx.y;
    const int v=vh*128+(blockIdx.x*blockDim.x+threadIdx.x)/Lanes;
    float4 state[groups];
#pragma unroll
    for(int j=0;j<groups;j++) state[j]=m[v*32+key+j*Lanes];
    for(int t=0;t<rows;t+=Tokens) {
        float4 qs[Tokens][groups],ks[Tokens][groups];
        float2 gs[Tokens];float vals[Tokens];
#pragma unroll
        for(int u=0;u<Tokens;++u) {
            const auto *h=qk+((t+u)*32+vh/3)*32+key;
#pragma unroll
            for(int j=0;j<groups;j++) {qs[u][j]=h[j*Lanes];ks[u][j]=h[512+j*Lanes];}
            gs[u]=gates[(t+u)*48+vh];vals[u]=float(x[(t+u)*10240+4096+v]);
        }
#pragma unroll
        for(int u=0;u<Tokens;++u) {
            auto g=gs[u];
#pragma unroll
            for(int j=0;j<groups;j++){
                auto &s=state[j];s.x*=g.x;s.y*=g.x;s.z*=g.x;s.w*=g.x;
            }
            float r=(vals[u]-sub_dot<Lanes>(state,ks[u]))*g.y;
#pragma unroll
            for(int j=0;j<groups;j++){
                auto &s=state[j];auto k=ks[u][j];
                s.x=fmaf(k.x,r,s.x);s.y=fmaf(k.y,r,s.y);s.z=fmaf(k.z,r,s.z);s.w=fmaf(k.w,r,s.w);
            }
            float y=sub_dot<Lanes>(state,qs[u]);
            if(key==0) out[(t+u)*6144+v]=__float2bfloat16_rn(y);
        }
    }
#pragma unroll
    for(int j=0;j<groups;j++) m[v*32+key+j*Lanes]=state[j];
}
