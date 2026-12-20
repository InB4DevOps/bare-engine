#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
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
    __shared__ B a[64][40], b[64][40];
    int t=threadIdx.x, r=t/4%8, s=t%4*2;
    int mi=blockIdx.y*64, ni=blockIdx.x*64;
    int row=t/64*32+r, col=t/32%2*32+r;
    float acc[2][4][4]={};
    for(int base=0;base<k;base+=32) {
        // A warp loads eight complete activation rows in 16-byte chunks.
        #pragma unroll
        for(int j=0;j<2;j++) {
            int i=t/4+j*32, l=t%4*8;
            uint4 chunk={};
            if(mi+i<m && base+l<k) chunk=*reinterpret_cast<const uint4*>(x+(mi+i)*k+base+l);
            *reinterpret_cast<uint4*>(&a[i][l])=chunk;
        }
        if(global) {
            // 32 weights and both 16-element scale groups per 128-bit load.
            if(t<64 && ni+t<n) {
                int p=(ni+t)*k+base;
                uint4 raw=*reinterpret_cast<const uint4*>(w+p/2);
                U words[]={raw.x,raw.y,raw.z,raw.w};
                #pragma unroll
                for(int g=0;g<2;g++) {
                    float f=fp8(scale[p/16+g])*(*global);
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        Byte q=Byte(words[2*g+j/4]>>(8*(j%4)));
                        float2 z=__half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(q,__NV_E2M1)));
                        *reinterpret_cast<U*>(&b[t][16*g+2*j])=pair(B(z.x*f),B(z.y*f));
                    }
                }
            }
        } else {
            #pragma unroll
            for(int j=0;j<16;j++) {
                int i=t/32+j*4,l=t%32,h=base+l,p=(ni+i)*k+h;
                float z=0;
                if(h<k && ni+i<n)
                    z=scale?ldexpf(fp8(w[p]),int(scale[p/32])-127):float(reinterpret_cast<const B*>(w)[p]);
                b[i][l]=B(z);
            }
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
                    mma(acc[i][j],load2(u),load2(u+320),load2(u+8),load2(u+328),load2(v),load2(v+8));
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
extern "C" __global__ void mg_norm(B *x,B *out,const B *w,const B *bias,
    int width,const int *gather,const int *scatter,int rows,float *error) {
    int i=blockIdx.x;
    x+=(gather?gather[i]:i)*width;
    // Carry the previous block's lost low bits into the input of this
    // block. Its BF16 output remains the ordinary pair of residual adds.
    if(error){
        error+=i*width;
        for(int j=threadIdx.x;j<width;j+=256) {
            float prior=float(x[j]);
            B restored=B(prior+error[j]);
            error[j]+=prior-float(restored);
            x[j]=restored;
        }
    }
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

extern "C" __global__ void split_rotate(const B *src,B *q,B *k,B *value,const int *idx,int width,int rows) {
    int i=blockIdx.x, p=idx[i];
    int j=threadIdx.x%48;
    float angle=(1+(j<24?p%width:p/width))*(1.f/powf(10000.f,(j%24)/24.f));
    float c=float(B(cosf(angle))), s=float(B(sinf(angle)));
    for(int d=threadIdx.x;d<768;d+=192) {
        int a=i*1536+d/48*96+j;
        int off=i*4608+d/48*96+j;
        value[a]=src[off+3072];
        value[a+48]=src[off+3072+48];
        for(int l=0;l<2;l++) {
            B *v=(l?k:q)+a;
            float lo=float(src[off+1536*l]), hi=float(src[off+1536*l+48]);
            v[0]=B(lo*c-hi*s);
            v[48]=B(hi*c+lo*s);
        }
    }
}

// One warp owns 16 queries. Keep running max, denominator and 96 output
// channels in registers. No causal mask or quadratic score workspace.
extern "C" __global__ void flash(const B *q,const B *k,const B *v,B *out,int start,int len) {
    __shared__ __align__(16) B keys[64][104], values[64][104];
    int r=threadIdx.x%32/4,s=threadIdx.x%4*2;
    int offset=start*1536+blockIdx.y*96;
    q+=offset; k+=offset; v+=offset; out+=offset;
    int qi=blockIdx.x*64+threadIdx.x/32*16+r;
    float acc[12][4]={}, mx[2]={-INFINITY,-INFINITY}, den[2]={};
    // Reduce 64 keys before rounding softmax weights to BF16. Visit the
    // partial tile first so the same running state handles all tail sizes.
    constexpr float log2_scale=1.4426950408889634f*.10206207261596575f;
    for(int base=(len-1)/64*64;base>=0;base-=64) {
        __syncthreads();
        #pragma unroll
        for(int j=0;j<6;j++){
            int t=threadIdx.x+j*128,row=t/12,off=t%12*8;
            int p=min(base+row,len-1)*1536+off;
            *reinterpret_cast<uint4*>(&keys[row][off])=*reinterpret_cast<const uint4*>(k+p);
            *reinterpret_cast<uint4*>(&values[row][off])=*reinterpret_cast<const uint4*>(v+p);
        }
        __syncthreads();
        float score[8][4]={};
        #pragma unroll
        for(int d=0;d<96;d+=16) {
            auto a=q+min(qi,len-1)*1536+d+s;
            auto b=q+min(qi+8,len-1)*1536+d+s;
            #pragma unroll
            for(int j=0;j<8;j++) {
                auto c=&keys[r+j*8][d+s];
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
            #pragma unroll
            for(int j=0;j<12;j++) {
                U x,y;
                U addr=__cvta_generic_to_shared(&values[8*t+threadIdx.x%16][j*8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(x),"=r"(y) : "r"(addr));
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
        // Exact high parts have an all-zero residual. Use unit scale to
        // avoid multiplying zero by an overflowing reciprocal.
        int exponent=peak==0.f?127:max(1,int(__float_as_uint(peak)>>23)-7);
        float factor=__uint_as_float(exponent<<23);
        Byte q=__nv_cvt_float_to_fp8(value/factor,__NV_SATFINITE,__NV_E4M3);
        packed[pass*count+i]=q;
        if(!(i%32)) packed[2*count+pass*(count/32)+i/32]=exponent;
        value-=factor*fp8(q);
    }
}


// 128 x 128 output tile. Eight warps share three 32-wide stages.
// XOR each sixteen-byte vector with the row to spread ldmatrix banks.
__device__ int swiz(int row,int half) {
    return row*32+((half^((row>>2)&1))*16);
}
__device__ void stage4(U *dst,const Byte *src) {
    U addr=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0],[%1],4;"::"r"(addr),"l"(src));
}
__device__ void stage16(Byte *dst,const Byte *src) {
    U addr=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(addr),"l"(src));
}
__device__ void fragment(U *v,const Byte *src) {
    U addr=__cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(addr));
}

// The side buffer tracks errors in both the projection and residual
// sum. Incorporate them at the next block boundary, leaving this block's
// BF16 result unchanged.
__device__ __forceinline__ void store_tile(float (&acc)[2][8][4],
    const B *bias, B *out, float *error, bool gelu, int m, int n,
    int mi,int ni,int row,int col,int r,int lane) {
    // Store adjacent column pairs together. Odd widths keep a scalar tail.
    #pragma unroll
    for(int i=0;i<32;i++){
        int y=mi+row+r+i/16*16+i%2*8, z=ni+col+i%16/2*8+lane*2;
        if(y<m && z<n){
            B v[2];
            int p=y*n+z;
            #pragma unroll
            for(int j=0;j<2;j++){
                if(z+j<n){
                    float a=acc[i/16][i%16/2][(i%2)*2+j]+(bias?float(bias[z+j]):0.f);
                    v[j]=B(a);
                    if(error) {
                        float prior=float(out[p+j]);
                        B next=B(prior+float(v[j]));
                        error[p+j]+=(prior-float(next))+a;
                        v[j]=next;
                    }
                    if(gelu) v[j]=B(.5f*float(v[j])*(1.f+erff(float(v[j])*.7071067811865475f)));
                    if(n%2) out[p+j]=v[j];
                }
            }
            if(!(n%2)) *reinterpret_cast<U*>(out+p)=pair(v[0],v[1]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256,2) mx_linear(const Byte *x,const Byte *w,const Byte *scale,
    const B *bias,B *out,int m,int n,int k,float *error) {
    __shared__ __align__(16) Byte tile[3][3][4096];
    __shared__ U scales[2][3][128];
    int t=threadIdx.x, r=t/4%8, lane=t%4;
    // Nearby CTAs share the same weight stripe in L2.
    int id=blockIdx.y*gridDim.x+blockIdx.x;
    int mi=(id%gridDim.y)*128, ni=(id/gridDim.y)*128;
    int row=t/64*32, col=t/32%2*64;
    int count=m*k;
    float acc[2][8][4]={};
    auto issue=[&](int b) {
        if(b<k/32){
            int st=b%3;
            int a=min(mi+t/2,m-1), z=min(ni+t/2,n-1);
            int off=swiz(t/2,t%2), h=b*32+t%2*16;
            stage16(tile[st][0]+off,x+a*k+h);
            stage16(tile[st][1]+off,x+count+a*k+h);
            stage16(tile[st][2]+off,w+z*k+h);
            // Fetch four exponents at once, overlapping the transfers
            // with the preceding two tiles. Preserve K=32,64 test tails.
            if(t<128 && !(b%4)){
                int p=min(mi+t,m-1)*(k/32)+b;
                int q=min(ni+t,n-1)*(k/32)+b;
                auto dst=scales[b/4%2];
                if(k%128==0) {
                    stage4(&dst[0][t],x+2*count+p);
                    stage4(&dst[1][t],x+2*count+count/32+p);
                    stage4(&dst[2][t],scale+q);
                } else {
                    U hi=0,lo=0,weight=0;
                    for(int j=0;j<min(4,k/32-b);j++){
                        hi|=U(x[2*count+p+j])<<(8*j);
                        lo|=U(x[2*count+count/32+p+j])<<(8*j);
                        weight|=U(scale[q+j])<<(8*j);
                    }
                    dst[0][t]=hi;dst[1][t]=lo;dst[2][t]=weight;
                }
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    issue(0);
    issue(1);
    for(int b=0;b<k/32;b++){
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        issue(b+2);
        int st=b%3;
        U bf[4][4];
        #pragma unroll
        for(int j=0;j<4;j++)
            fragment(bf[j],tile[st][2]+swiz(col+16*j+t%16,t/16%2));
        #pragma unroll
        for(int pass=0;pass<2;pass++){
            #pragma unroll
            for(int i=0;i<2;i++){
                U a[4];
                fragment(a,tile[st][pass]+swiz(row+16*i+t%16,t/16%2));
                U ax=scales[b/4%2][pass][row+i*16+r+(lane&1)*8]>>(8*(b%4));
                #pragma unroll
                for(int j=0;j<8;j++){
                    U bx=scales[b/4%2][2][col+j*8+r]>>(8*(b%4));
                    float *c=acc[i][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),
                          "r"(bf[j/2][j%2]),"r"(bf[j/2][2+j%2]),"r"(ax),"r"(bx));
                }
            }
        }
    }
    store_tile(acc,bias,out,error,false,m,n,mi,ni,row,col,r,lane);
}

// Expand static W4A16 weights once. Each thread consumes one 32-weight
// vector with two independently scaled halves, preserving low-nibble order.
extern "C" __global__ void expand_fc1(const uint4 *weights, const Byte *scales,
    const float *global, B *out) {
    int t=blockIdx.x*256+threadIdx.x;
    uint4 w=weights[t];
    U words[]={w.x,w.y,w.z,w.w};
    #pragma unroll
    for(int g=0;g<2;g++) {
        float f=fp8(scales[t*2+g])*(*global);
        #pragma unroll
        for(int j=0;j<8;j++){
            Byte q=Byte(words[g*2+j/4]>>(8*(j%4)));
            float2 z=__half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(q,__NV_E2M1)));
            *reinterpret_cast<U*>(out+t*32+g*16+j*2)=pair(B(z.x*f),B(z.y*f));
        }
    }
}

// 128 x 128 x 32, three stages. K is a multiple of 32. Each warp
// accumulates a 32 x 64 region and rounds before exact GELU.
__device__ int dense_off(int row,int chunk) {
    return row*64+((chunk^((row>>1)&3))*16);
}
extern "C" __global__ void __launch_bounds__(256,2) dense(
    const B *x,const B *w,const B *bias,B *out,int m,int n,int k,int gelu,float *error) {
    __shared__ __align__(16) Byte tiles[3][2][8192];
    int t=threadIdx.x, r=t/4%8, lane=t%4;
    // Nearby CTAs share the same weight stripe in L2.
    int id=blockIdx.y*gridDim.x+blockIdx.x;
    int mi=(id%gridDim.y)*128, ni=(id/gridDim.y)*128;
    if(k==8960){ mi=blockIdx.y*128;ni=blockIdx.x*128; }
    int row=t/64*32, col=t/32%2*64;
    float acc[2][8][4]={};
    auto issue=[&](int b) {
        if(b<k/32){
            #pragma unroll
            for(int j=0;j<2;j++) {
                int i=t/4+j*64, h=b*32+t%4*8;
                int off=dense_off(i,t%4);
                stage16(tiles[b%3][0]+off,(const Byte*)(x+min(mi+i,m-1)*k+h));
                stage16(tiles[b%3][1]+off,(const Byte*)(w+min(ni+i,n-1)*k+h));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    issue(0);
    issue(1);
    for(int b=0;b<k/32;b++){
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        issue(b+2);
        #pragma unroll
        for(int h=0;h<2;h++){
            U af[2][4],bf[4][4];
            #pragma unroll
            for(int i=0;i<2;i++)
                fragment(af[i],tiles[b%3][0]+dense_off(row+i*16+t%16,h*2+t/16%2));
            #pragma unroll
            for(int j=0;j<4;j++)
                fragment(bf[j],tiles[b%3][1]+dense_off(col+j*16+t%16,h*2+t/16%2));
            #pragma unroll
            for(int i=0;i<2;i++){
                #pragma unroll
                for(int j=0;j<8;j++)
                    mma(acc[i][j],af[i][0],af[i][1],af[i][2],af[i][3],
                        bf[j/2][j%2],bf[j/2][j%2+2]);
            }
        }
    }
    store_tile(acc,bias,out,error,gelu,m,n,mi,ni,row,col,r,lane);
}

// E4M3 scaled by a binary exponent fits exactly in BF16 over the
// checkpoint range. Expand FC2 once to avoid materializing a second
// activation plane for the widest projection in every layer.
extern "C" __global__ void expand_fc2(const Byte *w,const Byte *scales,B *dst) {
    int t=blockIdx.x*256+threadIdx.x;
    U data=reinterpret_cast<const U*>(w)[t];
    float scale=__uint_as_float(U(scales[t/8])<<23);
    #pragma unroll
    for(int i=0;i<4;i++) dst[t*4+i]=B(fp8(Byte(data>>(8*i)))*scale);
}
