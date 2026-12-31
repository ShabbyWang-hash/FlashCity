#include "keypatch.hpp"
namespace keypatch {
__global__ void update(Image image,int n,Setting cfg,const Patch* p,Estimate* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=refine(image,p,i,cfg);
}
void calculate(const Scene& s,const unsigned char* photo,Setting cfg,
               const vector<Patch>& p,vector<Estimate>& estimates){
    require(photo&&estimates.size()==p.size(),"Missing input to patch alignment");
    Gpu<Patch> a(p);
    Gpu<Estimate> b(p.size());
    update<<<ceildiv(int(p.size()),128),128>>>({photo,s.w,s.h},int(p.size()),cfg,a.p,b.p);
    b.download(estimates.data());
}
}
