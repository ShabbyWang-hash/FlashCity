#pragma once
#include "core.hpp"
// Each candidate predicts d_i(u) = c_i + n_i dot u, ||n_i||=1.
// This is E_u Var_i d_i(u) over a solid ball. It accounts for crossing
// planes even when all the intercepts agree at the exact query point.
// The identity uses E[u] = 0 and E[uu^T] = I * radius^2 / 5.
namespace plane_disagreement {
HD float energy(float mean,float second,V n,float radius){
    float v=fmaxf(0.f,second-mean*mean);
    return v+.2f*radius*radius*fmaxf(0.f,1.f-n.norm2());
}
HD float trust(float mean,float second,V n,float radius,float noise){
    if(!(noise>0))return 1.f;
    float var=energy(mean,second,n,radius);
    return (noise*noise)/(noise*noise+var);
}
}
