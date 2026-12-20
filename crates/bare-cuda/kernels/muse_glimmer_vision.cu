#include <cuda_bf16.h>
#include <cuda_fp8.h>
using B = __nv_bfloat16;
using U = unsigned;
using Byte = unsigned char;

__device__ U pair(B a, B b) {
    return U(__bfloat16_as_ushort(a)) | (U(__bfloat16_as_ushort(b)) << 16);
}
__device__ U load2(const B *p) { return *reinterpret_cast<const U*>(p); }
__device__ void mma(float *c, U a, U b, U d, U e, U x, U y) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a),"r"(b),"r"(d),"r"(e),"r"(x),"r"(y));
}
__device__ float fp8(Byte x) {
    __nv_fp8_e4m3 v;
    v.__x = x;
    return float(v);
}

// BF16 activations must not be rounded to FP8. Expand each 32-wide
// weight tile once in shared memory and feed BF16 MMA with FP32 accumulators.
extern "C" __global__ void linear(const B *x, const Byte *w, const Byte *scale,
    const float *global, const B *bias, B *out, int m, int n, int k, int gelu, const B *skip) {
    __shared__ B a[64][36], b[64][36];
    int t=threadIdx.x, r=t/4%8, s=t%4*2;
    int mi=blockIdx.y*64, ni=blockIdx.x*64;
    int row=t/64*32+r, col=t/32%2*32+r;
    float acc[2][4][4]={};
    for(int base=0;base<k;base+=32) {
        #pragma unroll
        for(int j=0;j<16;j++) {
            int i=t/32+j*4, l=t%32, h=base+l;
            a[i][l]=(h<k && mi+i<m)?x[(mi+i)*k+h]:B(0);
            int p=(ni+i)*k+h;
            float v=0;
            if(h<k && ni+i<n) {
                if(global) {
                    const float mag[]={0,.5f,1,1.5f,2,3,4,6};
                    int q=(w[p/2]>>(4*(p%2)))&15;
                    v=(q&8?-1:1)*mag[q&7]*fp8(scale[p/16])*(*global);
                } else if(scale) {
                    v=ldexpf(fp8(w[p]),int(scale[p/32])-127);
                } else v=float(reinterpret_cast<const B*>(w)[p]);
            }
            b[i][l]=B(v);
        }
        __syncthreads();
        #pragma unroll
        for(int h=0;h<32;h+=16) {
            #pragma unroll
            for(int i=0;i<2;i++) {
                B *u=&a[row+i*16][h+s];
                #pragma unroll
                for(int j=0;j<4;j++) {
                    B *v=&b[col+j*8][h+s];
                    mma(acc[i][j],load2(u),load2(u+288),load2(u+8),load2(u+296),load2(v),load2(v+8));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<32;i++) {
        int y=mi+row+i/16*16+i%4/2*8, z=ni+col-r+i%16/4*8+s+i%2;
        if(y<m && z<n) {
            int p=y*n+z;
            B v=B(acc[i/16][i%16/4][i%4]+(bias?float(bias[z]):0.f));
            if(gelu) v=B(.5f*float(v)*(1.f+erff(float(v)*.7071067811865475f)));
            out[p]=skip?v+skip[p]:v;
        }
    }
}

__device__ float sum(float v) {
    __shared__ float buf[8];
    int t=threadIdx.x;
    for(int i=16;i;i/=2) v+=__shfl_xor_sync(~0,v,i);
    __syncthreads();
    if(!(t%32)) buf[t/32]=v;
    __syncthreads();
    v=buf[t%8];
    for(int i=4;i;i/=2) v+=__shfl_xor_sync(~0,v,i);
    return v;
}

// Optional window gather and final channel-major shuffle scatter.
extern "C" __global__ void mg_norm(const B *x,B *out,const B *w,const B *bias,
    int width,const int *gather,const int *scatter,int rows) {
    int i=blockIdx.x;
    x+=(gather?gather[i]:i)*width;
    float mean=0, ss=0;
    if(w) {
        for(int j=threadIdx.x;j<width;j+=256) mean+=float(x[j]);
        mean=sum(mean)/width;
    }
    for(int j=threadIdx.x;j<width;j+=256) {
        float z=float(x[j])-mean;
        ss+=z*z;
    }
    float inv=rsqrtf(sum(ss)/width+1.e-5f);
    int dst=scatter?scatter[i]:i;
    for(int j=threadIdx.x;j<width;j+=256) {
        float z=(float(x[j])-mean)*inv;
        out[scatter?(dst/4*width+j)*4+dst%4:i*width+j]=B(w?z*float(w[j])+float(bias[j]):z);
    }
}

extern "C" __global__ void position(B *x,const B *table,int h,int w) {
    int i=blockIdx.x;
    float y=(i/w+.5f)*32/h-.5f, z=(i%w+.5f)*32/w-.5f;
    for(int j=threadIdx.x;j<1536;j+=256) {
        float v=0;
        for(int l=0;l<4;l++) {
            int a=int(floorf(y))+l/2, b=int(floorf(z))+l%2;
            if(U(a)<32 && U(b)<32)
                v+=float(table[(a*32+b)*1536+j])*((1-fabsf(y-a))*(1-fabsf(z-b)));
        }
        x[i*1536+j]+=B(v);
    }
}

extern "C" __global__ void rotate(B *q,B *k,const int *idx,int width,int rows) {
    int i=blockIdx.x, p=idx[i];
    int j=threadIdx.x%48;
    float angle=(1+(j<24?p%width:p/width))*(1.f/powf(10000.f,(j%24)/24.f));
    float c=float(B(cosf(angle))), s=float(B(sinf(angle)));
    for(int d=threadIdx.x;d<768;d+=192) {
        int a=i*1536+d/48*96+j;
        for(int l=0;l<2;l++) {
            B *v=(l?k:q)+a;
            float lo=float(v[0]), hi=float(v[48]);
            v[0]=B(lo*c-hi*s);
            v[48]=B(hi*c+lo*s);
        }
    }
}

// One warp owns 16 queries. Keep running max, denominator and 96 output
// channels in registers. No causal mask or quadratic score workspace.
extern "C" __global__ void flash(const B *q,const B *k,const B *v,B *out,int start,int len) {
    int r=threadIdx.x/4,s=threadIdx.x%4*2;
    int offset=start*1536+blockIdx.y*96;
    q+=offset; k+=offset; v+=offset; out+=offset;
    int qi=blockIdx.x*16+r;
    float acc[12][4]={}, mx[2]={-INFINITY,-INFINITY}, den[2]={};
    // Reduce 64 keys before rounding softmax weights to BF16. Visit the
    // partial tile first so the same running state handles all tail sizes.
    constexpr float log2_scale=1.4426950408889634f*.10206207261596575f;
    for(int base=(len-1)/64*64;base>=0;base-=64) {
        float score[8][4]={};
        #pragma unroll
        for(int d=0;d<96;d+=16) {
            auto a=q+min(qi,len-1)*1536+d+s;
            auto b=q+min(qi+8,len-1)*1536+d+s;
            #pragma unroll
            for(int j=0;j<8;j++) {
                auto c=k+min(base+r+j*8,len-1)*1536+d+s;
                mma(score[j],load2(a),load2(b),load2(a+8),load2(b+8),load2(c),load2(c+8));
            }
        }
        U prob[8][2];
        #pragma unroll
        for(int i=0;i<2;i++) {
            float top=mx[i];
            #pragma unroll
            for(int j=0;j<16;j++) {
                float &z=score[j/2][2*i+j%2];
                if(base+s+j/2*8+j%2>=len) z=-INFINITY;
                top=fmaxf(top,z);
            }
            top=fmaxf(top,__shfl_xor_sync(~0,top,1));
            top=fmaxf(top,__shfl_xor_sync(~0,top,2));
            float alpha=exp2f((mx[i]-top)*log2_scale);
            mx[i]=top;
            den[i]*=alpha;
            #pragma unroll
            for(int j=0;j<8;j++) {
                float u=exp2f(score[j][2*i]*log2_scale-top*log2_scale);
                float v=exp2f(score[j][2*i+1]*log2_scale-top*log2_scale);
                den[i]+=u+v;
                prob[j][i]=pair(B(u),B(v));
            }
            #pragma unroll
            for(int j=0;j<24;j++) acc[j/2][i*2+j%2]*=alpha;
        }
        #pragma unroll
        for(int t=0;t<8;t+=2) {
            int tile=base+8*t;
            #pragma unroll
            for(int j=0;j<12;j++) {
                auto c=v+j*8+r;
                U x=pair(c[min(tile+s,len-1)*1536],c[min(tile+s+1,len-1)*1536]);
                U y=pair(c[min(tile+s+8,len-1)*1536],c[min(tile+s+9,len-1)*1536]);
                mma(acc[j],prob[t][0],prob[t][1],prob[t+1][0],prob[t+1][1],x,y);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        float z=den[i];
        z+=__shfl_xor_sync(~0,z,1);
        z+=__shfl_xor_sync(~0,z,2);
        #pragma unroll
        for(int j=0;j<24;j++) if(qi+i*8<len)
            out[(qi+i*8)*1536+j/2*8+s+j%2]=B(acc[j/2][i*2+j%2]/z);
    }
}

// A native MX instruction takes two FP8 operands. Represent each BF16
// activation as a high part plus a separately scaled rounding residual.
// A single FP8 rounding loses four mantissa bits before every projection.
extern "C" __global__ void split_activation(const B *x, Byte *packed, int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=count) return; // count is a multiple of 32
    float value=float(x[i]);
    #pragma unroll
    for(int pass=0;pass<2;pass++) {
        float peak=fabsf(value);
        for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(~0,peak,d));
        int exponent=max(1,int(__float_as_uint(peak)>>23)-7);
        float factor=__uint_as_float(exponent<<23);
        Byte q=__nv_cvt_float_to_fp8(value/factor,__NV_SATFINITE,__NV_E4M3);
        packed[pass*count+i]=q;
        if(!(i%32)) packed[2*count+pass*(count/32)+i/32]=exponent;
        value-=factor*fp8(q);
    }
}

extern "C" __global__ void mx_linear(const Byte *x,const Byte *w,const Byte *scale,
    const B *bias,B *out,int m,int n,int k,const B *skip) {
    __shared__ U a[2][64][9], b[64][9];
    __shared__ Byte sa[2][64], sb[64];
    int t=threadIdx.x, r=t/4%8, lane=t%4;
    int mi=blockIdx.y*64, ni=blockIdx.x*64;
    int row=t/64*32+r, col=t/32%2*32+r;
    int count=m*k;
    float acc[2][4][4]={};
    for(int base=0;base<k;base+=32) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            int i=t/8+j*16, l=t%8;
            int p=min(mi+i,m-1)*k+base, z=min(ni+i,n-1)*k+base;
            b[i][l]=reinterpret_cast<const U*>(w+z)[l];
            a[0][i][l]=reinterpret_cast<const U*>(x+p)[l];
            a[1][i][l]=reinterpret_cast<const U*>(x+count+p)[l];
            if(!l) {
                sb[i]=scale[z/32];
                sa[0][i]=x[2*count+p/32];
                sa[1][i]=x[2*count+(count+p)/32];
            }
        }
        __syncthreads();
        #pragma unroll
        for(int pass=0;pass<2;pass++) {
            #pragma unroll
            for(int i=0;i<2;i++) {
                int y=row+16*i;
                U *lo=a[pass][y], *hi=a[pass][y+8];
                U ax=sa[pass][y+(lane&1)*8];
                #pragma unroll
                for(int j=0;j<4;j++) {
                    int z=col+8*j;
                    float *c=acc[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                        : "r"(lo[lane]),"r"(hi[lane]),"r"(lo[lane+4]),"r"(hi[lane+4]),
                          "r"(b[z][lane]),"r"(b[z][lane+4]),"r"(ax),"r"(U(sb[z])));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<32;i++) {
        int y=mi+row+i/16*16+i%4/2*8, z=ni+col-r+i%16/4*8+lane*2+i%2;
        if(y<m && z<n) {
            int p=y*n+z;
            B v=B(acc[i/16][i%16/4][i%4]+float(bias[z]));
            out[p]=skip?v+skip[p]:v;
        }
    }
}
