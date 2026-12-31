#pragma once
#include "core.hpp"
// Relative area in the plane of a reference triangle. If each vertex is
// allowed its own line segment, oriented area is multiaffine in the three
// fractions. A bound at all eight corners protects the entire box.
namespace chords {
struct Segment{
    V p,d;
    HD V at(float t)const{return p+d*t;}
};
HD float area_relative(V normal,V a,V b,V c){
    return normal.dot((b-a).cross(c-a));
}
HD bool corners(Segment a,Segment b,Segment c,V n,float threshold,float u){
    auto q=a.at(u),r=b.at(u),s=c.at(u);
    return area_relative(n,q,b.p,c.p)>threshold&&area_relative(n,a.p,r,c.p)>threshold
        && area_relative(n,a.p,b.p,s)>threshold&&area_relative(n,q,r,c.p)>threshold
        && area_relative(n,q,b.p,s)>threshold&&area_relative(n,a.p,r,s)>threshold
        && area_relative(n,q,r,s)>threshold;
}
// Find a common limit only when a face would be in danger. Once limited,
// further independent reductions at its three corners remain feasible.
// Fractions are quantized powers of two and only ever decrease.
HD int limit_motion(V a,V b,V c,V x,V y,V z,float floor,bool certify){
    V n=(b-a).cross(c-a);
    float threshold=n.norm2()*floor;
    Segment s{a,x-a},t{b,y-b},u{c,z-c};
    if(!certify&&area_relative(n,x,y,z)>threshold)return 0;
    for(int i=certify?0:1;i<11;++i){
        if(corners(s,t,u,n,threshold,1.f/(1<<i)))return i;
    }
    return 16;
}
HD float amount(int power){return power>=16?0.f:1.f/(1<<power);}
HD V clip(V a,V b,int power){return power==0?b:a+(b-a)*amount(power);}
}
