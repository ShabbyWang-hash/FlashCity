#pragma once
#include "core.hpp"
// A one-sided penalty on the order of signed distances along a normal.
// The majorizer uses a fixed, symmetric edge coefficient. Opposite surface
// normals do not demand an ordering, preserving genuine double-sided walls.
namespace ordering {
HD float unit(float x){return fminf(1.f,fmaxf(0.f,x));}
struct Edge {
    float w,bound,signal;
    HD float energy(float step)const{
        float e=fmaxf(0.f,bound-signal*step);
        return .5f*w*e*e;
    }
    // Descent direction for the *starting* endpoint (step = end - start).
    HD float correction(float step)const{
        return -w*signal*fmaxf(0.f,bound-signal*step);
    }
};
HD Edge edge(V n,V v,int axis,float sign,const MomentOptions& o){
    float cosine=n.dot(v);
    float parallel=unit((cosine-o.order_cos)/(1.f-o.order_cos));
    float l=axis==0?n.x:axis==1?n.y:n.z;
    float r=axis==0?v.x:axis==1?v.y:v.z;
    float u=.5f*(l+r),p=fabsf(u);
    // Uncertainty on the directional derivative includes the angle
    // change across a curved surface and quantization of a unit vector.
    float w=parallel*unit((p-o.order_axis)/(1.f-o.order_axis));
    float bound=o.order_floor*p-.5f*fabsf(l-r)-.012f;
    return {w*w,bound,(u>0?sign:-sign)};
}
struct Step {
    float change,total;
    HD void add(Edge e,float delta){
        total+=e.w;
        change+=e.correction(delta);
    }
    HD float solve(float shift,float mass,const MomentOptions& o)const{
        float pin=o.order_pin*(.22f+.78f*unit(mass));
        float update=shift+(change-pin*shift)/(total+pin);
        return fminf(o.order_limit,fmaxf(-o.order_limit,update));
    }
};
}
