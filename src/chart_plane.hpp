#pragma once
#include "core.hpp"
// Inverse depth is affine in the image for a plane. A pair of points
// determines only one gradient constraint. Among its feasible normals,
// choose the one most nearly facing both rays. No global axis is needed.
namespace chart_plane {
HD V facing(V a,V b,float ia,float ib){
    V sight=a.unit()+b.unit();
    // The direction is proportional to a/ia-b/ib. Centering the inverse
    // depths avoids an absolute scene scale in the degeneracy test.
    float mid=.5f*(ia+ib);
    V d=(a*ib-b*ia)*(1.f/mid);
    float energy=d.norm2();
    if(energy<1.e-10f)return sight.unit();
    V n=sight-d*(sight.dot(d)/energy);
    return n.unit();
}
HD V slope(const Camera& c,float span,V a,V b,float ia,float ib,bool pair){
    V n=pair?facing(a,b,ia,ib):a.unit();
    float cos=a.dot(n);
    if(!(cos>.08f*a.norm()))return {ia,0,0};
    float q=ia*span/cos;
    return {ia,q*c.rx.dot(n)/c.fx,q*c.ry.dot(n)/c.fy};
}
}
