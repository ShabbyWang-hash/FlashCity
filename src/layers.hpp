#pragma once
#include "core.hpp"

// The scale-free ratio of scatter through and along a local sheet is
// approximately zero on a plane, increasing at corners and in volumes.
// Propagation across a cluster of distinct returns tends to erase all but
// the strongest one. Use the *unsmoothed* estimate to modulate transport.
namespace layers {
HD float unit(float a){return fminf(1.f,fmaxf(0.f,a));}
HD float fraction(float variance,float span,float scale){
    float a=variance/(scale*(.03f+span));
    return a*a/(1.f+a*a);
}
// A ray continuing past a candidate can miss a sparse layer even when the
// candidate is correct. Require well separated real hits before relaxing
// this penalty. Free-space observations keep their full weight in isolation.
struct Decision {float penalty,weight,blend;};
HD Decision inspect(float fraction,float effective,float span,float hits,
                    float near,float free,const MomentOptions& o){
    float views=unit((effective-1.35f)/o.layer_views);
    float support=views*unit(span/o.layer_span)*unit(hits/.68f);
    float both=unit(near/(.25f+free+hits));
    float gate=fraction*support*((1.f-o.layer_back)+o.layer_back*both);
    float penalty=1.f+(o.layer_air-1.f)*gate;
    float weight=1.f+(o.layer_gain-1.f)*gate;
    return {penalty,weight,o.layer_eye*gate};
}
// A disagreement in the normals protects sharp ridges even when the
// individual points have a locally planar covariance.
HD float diffusion(float r,float squared_mean,const MomentOptions& o){
    float v=unit((1.f-squared_mean)/o.layer_arc);
    return (1.f-r)*(1.f-v)+o.layer_diffuse*(r+v-r*v);
}
}
