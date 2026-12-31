#pragma once
#include "core.hpp"
// Trilinear field and sign convention: positive in front of the surface.
// A cell has exactly one measured centroid at most. Every lattice corner
// consequently receives at most eight updates in one parallel sweep.
namespace contact {
HD float sat(float x){return fmaxf(0.f,fminf(1.f,x));}
HD V corner(int j){return V{float(j&1),float(j>>1&1),float(j>>2&1)};}
HD float hat(V t,int j){
    return ((j&1)?t.x:1.f-t.x)*((j&2)?t.y:1.f-t.y)*((j&4)?t.z:1.f-t.z);
}
// Inside a cell the directional derivative of a trilinear interpolant
// is multi-affine. Its global minimum is attained at a corner. Each
// gradient component is one forward edge difference at that corner.
HD float minimum(const float* v,V n){
    float a=1.e15f;
    for(int j=0;j<8;++j){
        V grad{v[j|1]-v[j&6],v[j|2]-v[j&5],v[j|4]-v[j&3]};
        a=fminf(a,grad.dot(n));
    }
    return a;
}
struct Model {
    float residual,repair;
    HD float update(int j,const float* f,V t,V n,float depth,const MomentOptions& o)const{
        float d=(corner(j)-t).dot(n);
        float fit=d-depth-f[j];
        float local=-o.contact_fit*residual+repair*d;
        return local+o.contact_plane*(fit-local);
    }
};
// A spatially constant correction changes the contact and leaves every
// derivative invariant. A linear ramp centred at t changes the directional
// derivatives by the same amount, leaving the measured contact unchanged.
// Both are reproduced exactly by trilinear interpolation. The guarantee
// applies to this *local* update, before blending neighbouring estimates.
HD Model project(const float* f,V t,V n,float depth,const MomentOptions& o){
    float e=depth;
    for(int j=0;j<8;++j)e+=f[j]*hat(t,j);
    float slope=o.contact_slope>0?o.contact_slope*fmaxf(0.f,o.contact_min-minimum(f,n)):0.f;
    return {e,slope};
}
// The low 16 bits accumulate weight, the upper half holds a nonnegative
// biased displacement. Each field is at most 8*8000, so there is no carry.
HD unsigned pack(float change,float strength,float clip){
    int mass=int(8000.f*sat(strength)+.5f);
    float t=sat(.5f+.5f*change/clip);
    unsigned value=unsigned(mass*t+.5f);
    return unsigned(mass)|(value<<16);
}
HD float unpack(unsigned v,const MomentOptions& o){
    float mass=float(v&65535u);
    return o.contact_rate*o.contact_clip*(2.f*float(v>>16)-mass)/fmaxf(1.f,mass+8000.f*o.contact_hold);
}
}
