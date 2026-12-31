#include "color_reduce.cuh"
// Reproduce libjpeg-turbo h2v2 fancy reconstruction and PIL's 22-bit
// separable bicubic reduction. Odd extents keep the last chroma sample.
// The full-size integer IDCT is shared with the original M1 codec.
namespace entropy {
__device__ __forceinline__ int interpolate420(const u8* p,int w,int h,int u,int v){
    int j=v>>1,i=u>>1;
    int a=max(0,min(w-1,i+((u&1)?1:-1)));
    int b=max(0,min(h-1,j+((v&1)?1:-1)));
    int c=3*int(p[j*w+i])+int(p[b*w+i]);
    int d=3*int(p[j*w+a])+int(p[b*w+a]);
    return ((3*c+d+8-(u&1))>>4)-128;
}
__global__ void fancy(const u8* yuv,u8* rgb,int w,int h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int u=i%w,v=i/w,n=((w+1)/2)*((h+1)/2);
    auto p=yuv+size_t(blockIdx.y)*(w*h+2*n);
    auto c=p+w*h;
    int l=p[i];
    int b=interpolate420(c,(w+1)/2,(h+1)/2,u,v);
    int r=interpolate420(c+n,(w+1)/2,(h+1)/2,u,v);
    auto dst=rgb+(size_t(blockIdx.y)*w*h+i)*3;
    dst[0]=clipped(l+((91881*r+32768)>>16));
    dst[1]=clipped(l+((-22554*b-46802*r+32768)>>16));
    dst[2]=clipped(l+((116130*b+32768)>>16));
}
struct FineRGB {
    Gpu<u8> planes;
    color_reduce::Plan plan;
    void allocate(int w,int h,const Scene& s,int batch,bool resize){
        planes.resize(size_t(batch)*(w*h+2*((w+1)/2)*((h+1)/2)));
        if(resize)plan.init(w,h,s.w,s.h,batch);
    }
    void convert(int w,int h,int n,const Scene& s,u8* full,u8* dst){
        fancy<<<dim3(ceildiv(w*h,256),n),256>>>(planes.p,full,w,h);
        if(plan.scratch.p)plan.convert(w,h,s.w,s.h,n,full,dst,nullptr);
    }
};
}
