#pragma once
#include "core.hpp"

// A trajectory looking inwards supplies no direct evidence that the space
// *around* it is a room. Require support from views looking away from the
// camera centroid. Angular variance rejects a rig just travelling forwards.
// This score only permits a completion attempt. Plane inliers, color and
// occlusion tests still determine which voxels can be added.
namespace layout {
inline double outward(const vector<Camera>& cameras){
    if(cameras.size()<4)return 0.;
    double inv=1./cameras.size(),x=0,y=0,z=0;
    for(const Camera& c:cameras){
        x+=c.center.x;y+=c.center.y;z+=c.center.z;
    }
    x*=inv;y*=inv;z*=inv;
    double mass=0,ux=0,uy=0,uz=0;
    for(const Camera& c:cameras){
        V f=c.rz.unit();
        ux+=f.x;uy+=f.y;uz+=f.z;
        double dx=c.center.x-x,dy=c.center.y-y,dz=c.center.z-z;
        double r=std::sqrt(dx*dx+dy*dy+dz*dz);
        if(r>0.)mass+=std::clamp(2.*(f.x*dx+f.y*dy+f.z*dz)/r,0.,1.);
    }
    return mass*inv*std::max(0.,1.-inv*inv*(ux*ux+uy*uy+uz*uz));
}
}
