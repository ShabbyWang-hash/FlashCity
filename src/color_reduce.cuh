#pragma once
#include "device.cuh"
#include "half_rgb.hpp"
// Integer bicubic convolution. Saturate and round after each axis just
// like the CPU reference. All formats use straight RGB values.
namespace color_reduce {
using u8=unsigned char;
__device__ __forceinline__ u8 clipped(int i){return u8(min(255,max(0,i)));}
template<int taps>
__global__ void horizontal(const u8* full,u8* tmp,int w,int h,int out,const half_rgb::Stencil* filter){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=h*out)return;
    int x=idx%out,y=idx/out;
    const auto& k=filter[x];
    const u8* p=full+3*((size_t(blockIdx.y)*h+y)*w+k.lo);
    int r=half_rgb::half,g=r,b=r;
    #pragma unroll
    for(int j=0;j<taps;++j){
        if(j<k.n){
            r+=p[3*j]*k.c[j];
            g+=p[3*j+1]*k.c[j];
            b+=p[3*j+2]*k.c[j];
        }
    }
    auto dst=tmp+(size_t(blockIdx.y)*h*out+idx)*3;
    dst[0]=clipped(r>>22);
    dst[1]=clipped(g>>22);
    dst[2]=clipped(b>>22);
}
template<int taps>
__global__ void vertical(const u8* tmp,u8* out,int w,int h,int rows,const half_rgb::Stencil* filter){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*rows*3)return;
    int y=i/(3*w);
    const auto& k=filter[y];
    const u8* p=tmp+3*(size_t(blockIdx.y)*h+k.lo)*w+(i%(3*w));
    int acc=half_rgb::half;
    #pragma unroll
    for(int j=0;j<taps;++j){
        if(j<k.n)acc+=int(p[3*j*w])*k.c[j];
    }
    out[size_t(blockIdx.y)*w*rows*3+i]=clipped(acc>>22);
}
struct Plan {
    Gpu<u8> scratch;
    Gpu<half_rgb::Stencil> x,y;
    int nx=0,ny=0;
    static int extent(Gpu<half_rgb::Stencil>& device,int source,int target){
        auto f=half_rgb::kernel(source,target);
        device.resize(f.size());device.upload(f.data());
        int n=0;
        for(auto& p:f)n=std::max(n,p.n);
        return n;
    }
    void init(int w,int h,int out,int rows,int batch){
        scratch.resize(size_t(batch)*out*h*3);
        nx=extent(x,w,out);ny=extent(y,h,rows);
    }
    void convert(int w,int h,int out,int rows,int n,const u8* full,u8* dest,cudaStream_t st){
        require(nx>0&&ny>0&&nx<=half_rgb::taps&&ny<=half_rgb::taps,"Invalid resize kernel");
        dim3 xgrid(ceildiv(out*h,256),n),ygrid(ceildiv(out*rows*3,256),n);
        if(nx<=10)horizontal<10><<<xgrid,256,0,st>>>(full,scratch.p,w,h,out,x.p);
        else horizontal<half_rgb::taps><<<xgrid,256,0,st>>>(full,scratch.p,w,h,out,x.p);
        if(ny<=10)vertical<10><<<ygrid,256,0,st>>>(scratch.p,dest,out,h,rows,y.p);
        else vertical<half_rgb::taps><<<ygrid,256,0,st>>>(scratch.p,dest,out,h,rows,y.p);
        GPU(cudaGetLastError());
    }
};
}
