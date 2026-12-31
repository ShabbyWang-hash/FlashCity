#pragma once
#include "core.hpp"
// A visibility query has a footprint in the image. Marginalize the four
// local pixels before counting supported cameras. A ray that grazes the
// tangent cannot confirm a distant measurement just because its residual
// projected on the normal is small.
namespace frustumvote {
HD float unit(float v){return fmaxf(0.f,fminf(v,1.f));}
HD float square(float v){return v*v;}
struct Hit {float score,offset,free,near;};
struct Acc {
    float sum=0,weight=0,shift=0,air=0,cover=0,best=0,nearest=0;
    HD void add(float pixel,float depth,float tangential2,float certainty,float scale,float band,float width){
        float a=pixel*certainty;
        float d=depth/scale;
        if(d< -1.f)air+=a*unit(-d-1.f);
        if(d>1.f)cover+=a*unit(d-1.f);
        if(fabsf(d)>=1.6f)return;
        float r2=tangential2/(width*width);
        float close=a/((1.f+2.5f*d*d)*(1.f+r2*r2));
        float w=close/(1.f+square(depth/band));
        weight+=w;shift+=w*depth;sum+=close;
        if(close>best){best=close;nearest=depth;}
    }
    HD Hit finish(float mass,float peak,float inhibit){
        float inv=1.f/fmaxf(.00001f,mass);
        float s0=sum*inv;
        float avg=shift/fmaxf(.00001f,weight);
        float a=peak*best,b=(1.f-peak)*s0;
        float agree=a+b;
        float forgive=1.f/(1.f+inhibit*(agree+.5f*cover*inv));
        return {agree,(a*nearest+b*avg)/fmaxf(.00001f,agree),air*inv*forgive,cover*inv};
    }
};
}
