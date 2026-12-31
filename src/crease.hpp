#pragma once
#include "core.hpp"

// Two tangent planes bounding a convex wedge induce the larger of their
// signed distances. For a recess take the smaller one. Infer the sign from
// covariance between the measured 3D centroids and their oriented normals.
namespace crease {
HD float unit(float v){return fmaxf(0.f,fminf(1.f,v));}
HD float extremum(float variance,float skew,float direction){
    float h=.5f*skew/fmaxf(variance,1.e-9f);
    return h+direction*sqrtf(fmaxf(0.f,h*h+variance));
}
struct Response {
    V tangent;
    float variance,cross,third;
};
HD float correction(Response r,const MomentOptions& o){
    float a=fmaxf(0.f,1.f-r.tangent.norm2());
    float flip=r.cross<0?-1.f:1.f;
    float activity=unit(a/o.crease_turn);
    float c2=r.cross*r.cross;
    float orient=c2/(c2+o.crease_noise*o.crease_noise);
    float v=fmaxf(r.variance,0.f),sd=sqrtf(v);
    float shift=flip*sd;
    if(o.crease_skew>0.f){
        float b=extremum(v,r.third,flip);
        float t=fminf(sd*1.85f,fmaxf(-sd*1.85f,b));
        shift+=o.crease_skew*(t-shift);
    }
    float m=activity*orient;
    float weight=o.crease_bias*r.cross;
    float step=weight+m*(o.crease_gain*shift-weight);
    return fminf(o.crease_clip,fmaxf(-o.crease_clip,step));
}
}
