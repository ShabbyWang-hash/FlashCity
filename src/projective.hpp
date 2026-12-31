#pragma once
#include "core.hpp"
// Projective displacement near the identity, modulo a similarity.
// Translation, skew and uniform scale account for seven unconstrained
// directions. The symmetric trace-free part has five coefficients. A
// change of the homogeneous denominator contributes three more.
// p is centered and in units of the RMS camera baseline.
namespace projective {
// The reduced families isolate the radial, perspective, deviatoric
// and similarity terms under the same soft quadratic radius bound.
inline int count(int mode){
    return (mode>=16?3+((mode&1)?3:0)+((mode&2)?5:0):8+((mode&1)?3:0))+((mode&4)?7:0);
}
inline void fields(V p,int mode,V* g){
    const auto [x,y,z]=p;
    const bool reduced=mode>=16;
    int i=0;
    if(!reduced||(mode&2)){
        g[i++]={x,-y,0};g[i++]={x,y,-2*z};
        g[i++]={y,x,0};g[i++]={z,0,x};g[i++]={0,z,y};
    }
    float b=(reduced||(mode&2))?1.f/std::sqrt(1.f+.35f*p.norm2()):1.f;
    if(!reduced||(mode&1)){
        g[i++]=p*(b*x);g[i++]=p*(b*y);g[i++]=p*(b*z);
    }
    if(reduced||(mode&1)){
        float t=p.norm2()*b;
        g[i++]={t,0,0};g[i++]={0,t,0};g[i++]={0,0,t};
    }
    if(mode&4){
        g[i++]={1,0,0};g[i++]={0,1,0};g[i++]={0,0,1};
        g[i++]={0,-z,y};g[i++]={z,0,-x};g[i++]={-y,x,0};
        g[i++]=p;
    }
}
}
