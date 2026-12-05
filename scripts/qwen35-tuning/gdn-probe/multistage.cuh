template<int Lanes,int Tokens,int Warps,int Values>
__global__ void rec_multi(const __nv_bfloat16 *__restrict__ x,const float4 *__restrict__ qk,
                          const float2 *__restrict__ gates,float4 *__restrict__ m,uint32_t rows,
                          __nv_bfloat16 *__restrict__ out) {
    constexpr int groups=32/Lanes, tile_values=32*Warps/Lanes*Values;
    const int key=threadIdx.x%Lanes,vh=blockIdx.y,v0=vh*128+blockIdx.x*tile_values,v=v0+threadIdx.x/Lanes*Values;
    __shared__ TileAll<Tokens,tile_values> cache[2]; stage_all(cache[0],qk,gates,x,0,vh,v0);
    float4 state[Values][groups];
#pragma unroll
    for(int i=0;i<Values;++i)
#pragma unroll
        for(int j=0;j<groups;j++) state[i][j]=m[(v+i)*32+key+j*Lanes];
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
            }
#pragma unroll
            for(int i=0;i<Values;++i) {
#pragma unroll
                for(int j=0;j<groups;j++) {
                    auto &s=state[i][j];s.x*=g.x;s.y*=g.x;s.z*=g.x;s.w*=g.x;
                }
                float r=(float(cache[tile].v[u][threadIdx.x/Lanes*Values+i])-sub_dot<Lanes>(state[i],k))*g.y;
#pragma unroll
                for(int j=0;j<groups;j++){
                    auto &s=state[i][j];auto kj=k[j];
                    s.x=fmaf(kj.x,r,s.x);s.y=fmaf(kj.y,r,s.y);s.z=fmaf(kj.z,r,s.z);s.w=fmaf(kj.w,r,s.w);
                }
                float y=sub_dot<Lanes>(state[i],q);
                if(key==0) out[(t+u)*6144+v+i]=__float2bfloat16_rn(y);
            }
        }
    }
#pragma unroll
    for(int i=0;i<Values;++i)
#pragma unroll
        for(int j=0;j<groups;j++) m[(v+i)*32+key+j*Lanes]=state[i][j];
}
