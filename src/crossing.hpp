#pragma once
#include "core.hpp"
// Separate sample existence from support for drawing a zero crossing.
// Keep weak but finite observations outside the surface. Certify the
// contour using linearly interpolated confidence on the actual edges.
// Corner order is binary XYZ (x is low bit), independent of the MC table.
namespace rootcheck {
struct Sample {float d;int q;};
HD int encode(float ratio,float squared_alignment,const MomentOptions& o){
    if(!(ratio>=o.cross_floor)||!(squared_alignment>=o.cross_alignment*o.cross_alignment))return 0;
    float a=fminf(1.f,squared_alignment);
    float m=ratio*a*a;
    // 32 is exactly unit confidence. Saturate large weights to limit
    // the ability of one endpoint to compensate for another.
    return 1+int(fminf(254.f,fmaxf(0.f,m*32.f-1.f)));
}
HD bool pair(Sample a,Sample b,float threshold){
    if((a.d>0)==(b.d>0))return true;
    return (a.q-threshold)*fabsf(b.d)+(b.q-threshold)*fabsf(a.d)>=0.f;
}
HD bool supported(const Sample* c,float mass,float average){
    int total=0;
    #ifdef __CUDA_ARCH__
    #pragma unroll
    #endif
    for(int j=0;j<8;++j)total+=c[j].q;
    if(total<average*256.f)return false;
    // Every endpoint belongs to exactly three possible edge tests.
    float t=mass*32.f;
    #ifdef __CUDA_ARCH__
    #pragma unroll
    #endif
    for(int j=0;j<8;j+=2)if(!pair(c[j],c[j+1],t))return false;
    #ifdef __CUDA_ARCH__
    #pragma unroll
    #endif
    for(int j=0;j<8;++j)if(!(j&2)&&!pair(c[j],c[j+2],t))return false;
    #ifdef __CUDA_ARCH__
    #pragma unroll
    #endif
    for(int j=0;j<4;++j)if(!pair(c[j],c[j+4],t))return false;
    return true;
}
}
