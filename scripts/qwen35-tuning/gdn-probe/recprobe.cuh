// All calls without snapshots. Preload a stripe of independent inputs before
// entering the dependent state updates.
template<int Tokens, int Values>
__global__ void rec_tiles(const __nv_bfloat16 *__restrict__ filtered, const float4 *__restrict__ qk,
                          const float2 *__restrict__ gates, float4 *__restrict__ matrix,
                          uint32_t rows, __nv_bfloat16 *__restrict__ out) {
    const int lane = threadIdx.x % 32, vh = blockIdx.y, kh = vh / 3;
    const int v = vh * 128 + (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Values;
    float4 state[Values];
#pragma unroll
    for (int i=0;i<Values;++i) state[i]=matrix[(v+i)*32+lane];
    for (int t=0;t<rows;t+=Tokens) {
        float4 qs[Tokens],ks[Tokens];
        float2 gs[Tokens];
        __nv_bfloat16 vs[Tokens][Values];
#pragma unroll
        for (int u=0;u<Tokens;++u) {
            const float4 *h = qk + ((t+u)*32+kh)*32+lane;
            qs[u]=h[0];ks[u]=h[512];gs[u]=gates[(t+u)*48+vh];
            memcpy(vs[u], filtered+(t+u)*10240+4096+v, Values*2);
        }
#pragma unroll
        for (int u=0;u<Tokens;++u) {
            auto k=ks[u],q=qs[u]; auto g=gs[u];
            __nv_bfloat16 ys[Values];
#pragma unroll
            for (int i=0;i<Values;++i) {
                auto &s=state[i];
                s.x*=g.x;s.y*=g.x;s.z*=g.x;s.w*=g.x;
                float residual=(float(vs[u][i])-delta_dot(s,k))*g.y;
                s.x=fmaf(k.x,residual,s.x);s.y=fmaf(k.y,residual,s.y);
                s.z=fmaf(k.z,residual,s.z);s.w=fmaf(k.w,residual,s.w);
                ys[i]=__float2bfloat16_rn(delta_dot(s,q));
            }
            if (!lane) memcpy(out+(t+u)*6144+v,ys,Values*2);
        }
    }
#pragma unroll
    for(int i=0;i<Values;++i) matrix[(v+i)*32+lane]=state[i];
}
#include "subwarp.cuh"
#include "staged.cuh"
#include "allstage.cuh"
#include "multistage.cuh"
void recur(){
    constexpr int n=512,s=48*128*128;
    auto x=allocate<__nv_bfloat16>(n*10240),o=allocate<__nv_bfloat16>(n*6144);
    auto qk=allocate<float4>(n*1024),state=allocate<float4>(s/4),start=allocate<float4>(s/4);auto g=allocate<float2>(n*48);
    fill(x,n*10240,97); fill((float*)qk,n*4096,23,0.07f);fill((float*)g,n*96,45,0.25f,0.70f);fill((float*)start,s,81);
    auto reset=[&]{OK(cudaMemcpy(state,start,s*4,cudaMemcpyDeviceToDevice));};
    auto baseline=[&]{qwen35_delta_recur<<<dim3(8,48),128>>>(x,qk,g,state,n,o,nullptr,nullptr,nullptr);};
    reset(); baseline();auto ref_o=host((uint16_t*)o,n*6144);auto ref_s=host((uint32_t*)state,s);timeit("baseline",baseline);
#define REC(T,V,W) { auto fn=[&]{rec_tiles<T,V><<<dim3(128/(W*V),48),32*W>>>(x,qk,g,state,n,o);};reset();fn();if(host((uint16_t*)o,n*6144)!=ref_o||host((uint32_t*)state,s)!=ref_s){fprintf(stderr,"rec mismatch %d/%d/%d\n",T,V,W);exit(3);}timeit("REC t" #T " v" #V " w" #W,fn);}
#ifdef MULTI
#define MUL(L,T,W,V) { auto fn=[&]{rec_multi<L,T,W,V><<<dim3(128*L/(32*W*V),48),32*W>>>(x,qk,g,state,n,o);};reset();fn();if(host((uint16_t*)o,n*6144)!=ref_o||host((uint32_t*)state,s)!=ref_s){fprintf(stderr,"multi mismatch %d/%d/%d/%d\n",L,T,W,V);exit(3);}timeit("multi lanes" #L " tokens" #T " w" #W " v" #V,fn);}
    MUL(4,8,2,2) MUL(4,8,4,2) MUL(4,8,8,2) MUL(8,8,4,2) MUL(8,8,8,2) MUL(8,8,4,4) MUL(16,8,4,2) MUL(16,8,4,4)
#elif defined(ALL)
#define AL(L,T,W) { auto fn=[&]{rec_all<L,T,W><<<dim3(128*L/(32*W),48),32*W>>>(x,qk,g,state,n,o);};reset();fn();if(host((uint16_t*)o,n*6144)!=ref_o||host((uint32_t*)state,s)!=ref_s){fprintf(stderr,"stage mismatch %d/%d/%d\n",L,T,W);exit(3);}timeit("all lanes" #L " tokens" #T " w" #W,fn);}
    AL(4,4,4) AL(4,8,4) AL(4,16,4) AL(4,4,8) AL(4,8,8) AL(4,16,8) AL(2,8,4) AL(2,8,8) AL(8,8,8)
#elif defined(SHIP)
    auto production=[&]{qwen35_delta_recur_prefill<<<dim3(4,48),128>>>(x,qk,g,state,n,o);};
    reset();production();
    if(host((uint16_t*)o,n*6144)!=ref_o||host((uint32_t*)state,s)!=ref_s) exit(4);
    timeit("production",production);
    reset();
    int start_row=0;
    for (int length : {1,7,64,65,128,247}) {
        auto *xx=x+start_row*10240;auto *qq=qk+start_row*1024;
        auto *gg=g+start_row*48;auto *oo=o+start_row*6144;
        if(length>=64 && length%8==0)
            qwen35_delta_recur_prefill<<<dim3(4,48),128>>>(xx,qq,gg,state,length,oo);
        else
            qwen35_delta_recur<<<dim3(length>=64?8:32,48),128>>>(xx,qq,gg,state,length,oo,nullptr,nullptr,nullptr);
        start_row+=length;
    }
    if(start_row!=n||host((uint16_t*)o,n*6144)!=ref_o||host((uint32_t*)state,s)!=ref_s) exit(5);
    puts("PASS: baseline vs production vs chunks 1+7+64+65+128+247: all 3145728 outputs and 786432 state elements bit-identical");
#elif defined(STAGED)
#define STAGE(L,T,W) { auto fn=[&]{rec_stage<L,T><<<dim3(128*L/(32*W),48),32*W>>>(x,qk,g,state,n,o);};reset();fn();if(host((uint16_t*)o,n*6144)!=ref_o||host((uint32_t*)state,s)!=ref_s){fprintf(stderr,"stage mismatch %d/%d/%d\n",L,T,W);exit(3);}timeit("stage lanes" #L " tokens" #T " w" #W,fn);}
#ifdef TUNE
    STAGE(4,4,4) STAGE(4,8,4) STAGE(4,16,4) STAGE(4,4,8) STAGE(4,8,8) STAGE(4,16,8) STAGE(4,8,16)
    STAGE(2,4,2) STAGE(2,4,4) STAGE(2,8,4) STAGE(2,8,8) STAGE(2,16,4)
    STAGE(1,4,2) STAGE(1,8,2) STAGE(1,8,4) STAGE(8,4,8) STAGE(8,4,16)
#else
    STAGE(8,4,4) STAGE(8,8,4) STAGE(8,16,4) STAGE(8,8,8) STAGE(16,8,4) STAGE(4,8,4) STAGE(4,8,2) STAGE(8,8,2)
#endif
#elif !defined(SUB)
    REC(1,4,4) REC(2,4,4) REC(4,4,4) REC(8,4,4) REC(4,2,4) REC(4,8,4) REC(4,4,1) REC(4,4,8) REC(4,4,2) REC(8,2,4) REC(2,8,4)
#else
#define SUBCASE(L,T,W) { auto fn=[&]{rec_sub<L,T><<<dim3(128*L/(32*W),48),32*W>>>(x,qk,g,state,n,o);};reset();fn();if(host((uint16_t*)o,n*6144)!=ref_o||host((uint32_t*)state,s)!=ref_s){fprintf(stderr,"sub mismatch %d/%d/%d\n",L,T,W);exit(3);}timeit("sub lanes" #L " tokens" #T " w" #W,fn);}
    SUBCASE(16,1,4) SUBCASE(16,2,4) SUBCASE(16,4,4) SUBCASE(8,1,4) SUBCASE(8,2,4) SUBCASE(8,4,4) SUBCASE(4,1,4) SUBCASE(4,2,4) SUBCASE(4,4,4) SUBCASE(8,2,2) SUBCASE(8,2,8)
#endif
}
