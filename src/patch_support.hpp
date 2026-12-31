#pragma once
#include "radiometry.hpp"
// Cross-view photoconsistency in a fixed tangent chart. Each camera sees
// the same four world-space points. Eliminate one additive exposure offset
// and regularize unit contrast with the sensor noise. The sum of pairwise
// dot products can be evaluated in linear time, explicitly removing all
// self-pairs. A single image cannot vote for a patch by itself.
namespace patch_support {
struct Summary {
    V mean{};
    float w=0,w2=0,self=0,texture=0;
    HD void add(float xp,float xm,float yp,float ym,float mass,float noise){
        // An orthonormal change of basis on the mean-free subspace of R^4.
        V residual{.70710678f*(xp-xm),.70710678f*(yp-ym),.5f*(xp+xm-yp-ym)};
        float energy=residual.norm2();
        float precision=1.f/(energy+4.f*noise*noise);
        V v=residual*(mass*sqrtf(precision));
        mean=mean+v;
        w+=mass;w2+=mass*mass;
        self+=v.norm2();
        texture+=mass*energy*precision;
    }
    HD void sample(radiometry::Photo film,int index,Camera camera,V p,V a,V b,float weight,float noise){
        V q=camera.camera(p),u=camera.rotate(a),v=camera.rotate(b);
        float xp=radiometry::sample(film,q+u,V{},camera,index).y;
        float xm=radiometry::sample(film,q-u,V{},camera,index).y;
        float yp=radiometry::sample(film,q+v,V{},camera,index).y;
        float ym=radiometry::sample(film,q-v,V{},camera,index).y;
        if(xp>=0&&xm>=0&&yp>=0&&ym>=0)add(xp,xm,yp,ym,weight,noise);
    }
    HD float correlation()const{
        return fminf(1.f,fmaxf(-1.f,(mean.norm2()-self)/fmaxf(1.e-5f,w*w-w2)));
    }
    HD float mass()const{return texture/fmaxf(.001f,w);}
    HD float likelihood(float diffuse,float angular,const MomentOptions& o)const{
        if(!(w*w>1.5f*w2))return diffuse;
        float agreement=correlation();
        float e=(agreement-o.chart_min)/(1.f-o.chart_min);
        float veto=fmaxf(0.f,(mass()-agreement)*o.chart_veto);
        return fmaxf(diffuse/(1.f+veto*veto),angular*fmaxf(0.f,e)*o.chart_repeat);
    }
};
}
