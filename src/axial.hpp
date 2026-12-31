#pragma once
#include "core.hpp"
// The point error of a calibrated stereo pair is concentrated along the
// camera ray. Use a ratio of geometric scatter to expected measurement
// scatter in that direction. e is a weighted mean of unit rays. Its
// missing squared length is the trace of the within-site directional
// covariance. Approximate that unknown residual by an isotropic tensor.
namespace axial {
HD float diagonal(V e,float gain){
    return (1.f-gain)+gain*fmaxf(0.f,1.f-e.norm2())/3.f;
}
HD V tensor(V ray,V n,float gain){
    return n*diagonal(ray,gain)+ray*(gain*n.dot(ray));
}
HD float scale(V ray,V n,float gain){
    float a=ray.dot(n);
    return diagonal(ray,gain)+gain*a*a;
}
// Inverse iteration for the smallest generalized eigenvector C n = l B n.
// adj(C) and inv(C) differ by a scalar which disappears at normalization.
template<class Cov>
HD V normal(const Cov& cov,V eye,float gain){
    V n=eye.unit();
    for(int k=0;k<4;++k)n=cov.adj(tensor(eye,n,gain)).unit();
    return n;
}
}
