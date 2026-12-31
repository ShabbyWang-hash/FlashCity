#pragma once
#include "core.hpp"
// Pull the covector of an affine inverse depth in the peer image back to
// the reference camera. At pixel x write H = A(x) + r t. The peer depth
// equals H.z / r, thus its plane implies r = m.H and r = m.A / (1 - m.t).
// A negative denominator would place the plane behind the reference eye
// for this orientation. Linear coefficients use full-resolution pixels.
HD V pullback(V A,V du,V dv,V t,float x,float y,float r,float dx,float dy){
    V m{dx,dy,r-x*dx-y*dy};
    float den=1.f-m.dot(t);
    if(!(den>.15f&&den<6.f))return {};
    return V{m.dot(A),m.dot(du),m.dot(dv)}*(1.f/den);
}
