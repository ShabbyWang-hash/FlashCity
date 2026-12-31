#pragma once
#include "core.hpp"
// Conditional on the camera estimate, consider the residual of one view
// excluded from its own 3D landmark fit. Woodbury in image coordinates
// yields (I-H)^-1 e, where H = weight * J * normal^-1 * J^T. A high
// leverage view can otherwise have a tiny residual despite being wrong.
// A fraction below one leaves some influence in the landmark for stability.
// A fraction of zero gives the conventional in-sample squared residual.
namespace influence {
struct Error {float u,v;};
template<class B>
inline Error leave(const B& inverse,V a,V b,float weight,float x,float y,float fraction){
    V u=inverse.apply(a),v=inverse.apply(b);
    float w=weight*fraction;
    float d=1.f-w*a.dot(u),f=1.f-w*b.dot(v),e=w*.5f*(a.dot(v)+b.dot(u));
    float determinant=d*f-e*e;
    if(!(determinant>1.e-6f&&d>0&&f>0))return {x,y};
    return {(x*f+y*e)/determinant,(y*d+x*e)/determinant};
}
template<class B>
inline float energy(const B& inverse,V a,V b,float weight,float x,float y,float fraction,float scale){
    auto z=leave(inverse,a,b,weight,x,y,fraction);
    // Interpolate between the uncertainty-normalized and deleted costs.
    float normalized=x*z.u+y*z.v;
    return std::max(0.f,normalized+scale*(z.u*z.u+z.v*z.v-normalized));
}
}
