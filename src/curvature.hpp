#pragma once
#include "core.hpp"
// In a tangent chart regress signed height h against squared relative
// radius u. The intercept removes the mean bias of a quadratic surface
// under a centered radially symmetric footprint. A ridge on the slope
// controls the extrapolation when every observation has the same radius.
// Quantized moments make the reduction independent of bin insertion order.
namespace radial {
struct Fit {
    int w,h,u,uu,uh;
    HD void add(float dist,float radius,float weight){
        int m=int(fminf(4.f,fmaxf(0.f,weight))*256.f+.5f);
        float z=fminf(7.f,fmaxf(-7.f,dist)),x=fminf(1.f,fmaxf(0.f,radius));
        w+=m;
        h+=int(nearbyintf(32.f*m*z));
        u+=int(nearbyintf(192.f*m*x));
        uu+=int(nearbyintf(192.f*m*x*x));
        uh+=int(nearbyintf(32.f*m*x*z));
    }
    HD float predict(float adjust,float ridge,float clamp)const{
        if(w<1)return 0.f;
        float scale=1.f/w;
        float z=h*scale/32.f,x=u*scale/192.f;
        float var=fmaxf(0.f,uu*scale/192.f-x*x);
        float cov=uh*scale/32.f-x*z;
        float correct=adjust*x*cov/(var+ridge);
        return z-fminf(clamp,fmaxf(-clamp,correct));
    }
};
}
