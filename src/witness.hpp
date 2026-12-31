#pragma once
#include "core.hpp"
// A voxel can contain a real observation even when it lies at the
// junction of two surfaces. Query a second source of evidence there.
// Count initial measured cameras before projecting to a fitted tangent.
// A 32-bucket mask undercounts collisions. No pixel multiplicity can
// make a single camera pass the independence or angular separation gates.
namespace witness {
HD float saturate(float x){return fminf(1.f,fmaxf(0.f,x));}
HD float sq(float x){return x*x;}
HD unsigned bucket(unsigned view){
    return 1u<<(view&31);
}
struct Vote {float floor,tilt,anchor;};
HD Vote infer(V eye,V n,int frames,float density,float variance,float cover,
              float hits,float through,const MomentOptions& o){
    if(frames<2||eye.norm2()<.0025f)return {};
    float independent=saturate((frames-1.f)/(o.witness_views-1.f));
    float spread=(1.f-eye.norm2())*frames/(frames-1.f);
    float angle=saturate((spread-.12f*sq(o.witness_angle))/(.88f*sq(o.witness_angle)));
    float mass=saturate((density-.85f)/o.witness_weight);
    float face=saturate((eye.dot(n)+.06f)/o.witness_face);
    float support=sq(independent)*angle*mass*face;
    float hazard=through/(.8f+hits);
    float valid=1.f/(1.f+o.witness_air*hazard);
    float signal=variance/(.018f+cover);
    float rough=sq(signal)/(sq(signal)+sq(o.witness_scale));
    float strength=support*valid;
    float gate=o.witness_regular+(1.f-o.witness_regular)*rough;
    return {o.witness_gain*o.strength*strength*gate,
            o.witness_tilt*strength*rough,o.witness_anchor*strength*rough};
}
template<class Sample,class Plane>
HD void correct(Sample q,Plane& p,float hits,float through,const MomentOptions& o){
    auto k=infer(q.eye,p.n,int(q.rgb.w),q.weight,p.residual,p.cover,hits,through,o);
    float prior=p.quality;
    p.quality=fmaxf(p.quality,k.floor);
    float a=k.tilt/(1.f+prior);
    if(a>0.f){
        V n=(p.n*(1.f-a)+q.eye.unit()*a).unit();
        p.delta*=p.n.dot(n);
        p.n=n;
    }
    p.delta*=1.f-k.anchor;
}
}
