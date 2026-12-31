#pragma once
#include "core.hpp"

// A pair of similar bearings provides little independent geometric evidence.
// For rays (u_i,w_i,e_i) use w_i w_j ||u_i - u_j||² on unordered pairs.
// Their common 1-D translation, angular mass and leave-one-ray-out depth
// variance need only first and second scalar and vector moments. The
// measurement is signed along the estimated surface normal, in voxel units.
namespace parallax_pairs {
struct Estimate {
    float mass,offset,variance;
};
struct Moments {
    float first=0,second=0;
    V linear{},quadratic{};
    HD void add(V u,float w,float e){
        float we=w*e,wee=we*e;
        first+=we;second+=wee;
        linear=linear+u*we;quadratic=quadratic+u*wee;
    }
    HD Estimate estimate(float weight,V bearings) const {
        float mass=weight*weight-bearings.norm2();
        // One ray and a bundle of copies of that ray both have zero mass.
        if(!(mass>1.e-5f*weight*weight))return {};
        float mean=first*weight-linear.dot(bearings);
        float error=second*weight-quadratic.dot(bearings)-(first*first-linear.norm2());
        float inv=1.f/mass;
        return {mass,mean*inv,fmaxf(0.f,error*inv)};
    }
};
HD float cap(float v){return fminf(1.f,fmaxf(0.f,v));}
HD float square(float v){return v*v;}
template<class Plane>
HD void fuse(Plane& f,const Estimate& a,float visibility,float face,float relaxation,const MomentOptions& o){
    if(!(a.mass>0)){f.quality=0;return;}
    // Treat a coherent collection of well-separated rays as an observation.
    // The prior sets a signal level in angular support, independent of the
    // number of possible camera pairs and the position of the camera rig.
    float prior=square(o.pair_scale*o.diversity*o.votes);
    float support=a.mass/(a.mass+prior);
    float precision=1.f/(1.f+a.variance/square(o.pair_noise*o.band));
    float evidence=support*precision;
    float facing=cap(face/o.facing);
    float shift=o.pair_shift*a.offset*relaxation*evidence;
    f.delta+=fmaxf(-.6f,fminf(.6f,shift));
    float stable=1.f/(1.f+o.clean*f.residual/(.025f+f.cover));
    float trust=visibility*evidence*facing;
    float fitted=f.quality*square(trust*stable);
    // A good ray pair can supply an independent constraint in a locally
    // under-populated covariance neighborhood. Its influence still falls
    // with disagreement, free-space evidence and grazing incidence.
    float observed=o.strength*o.pair_release*square(trust);
    f.quality=fitted+observed;
}
}
