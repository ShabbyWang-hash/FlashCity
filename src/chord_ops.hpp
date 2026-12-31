#pragma once
#include "core.hpp"
// The CPU experiment and the native CUDA pipeline use the same update.
namespace chords {
HD float saturate(float x){return fminf(1.f,fmaxf(x,0.f));}
HD float inverse_root(float x){
#ifdef __CUDA_ARCH__
    return rsqrtf(x);
#else
    return 1.f/std::sqrt(x);
#endif
}
struct Params {
    float scale,angular,pin,arc,prior,range,tangent,rate;
    int warm;
};
HD V normal(V v,V fallback){
    float n=v.norm2();
    return n>1.e-9f?v*inverse_root(n):fallback;
}
HD float reliability(float dot,float angular){
    float q=fmaxf(0.f,1.f-dot)*angular;
    return 1.f/(1.f+q*q);
}
struct Graph {
    const int* offset;const int* size;const int* neighbors;
};
template<class Point> HD void diffuse_at(int i,Graph graph,const Point* verts,const V* base,const V* input,V* result,Params p,int pass){
    int first=graph.offset[i],len=abs(graph.size[i]);
    V x=verts[i].p,ni=input[i];
    float mass=0;
    V sum{};
    for(int k=0;k<len;++k){
        int j=graph.neighbors[first+k];
        V b=input[j],w=(verts[j].p-x)*p.scale;
        float cosine=ni.dot(b);
        float align=pass<p.warm?saturate(1.25f*cosine+.25f):
                       reliability(cosine,p.angular)*saturate(2.f*cosine);
        float t=align/(.5f+w.norm2()*.42f);
        sum=sum+b*t;mass+=t;
    }
    float seed=p.prior*mass;
    result[i]=normal(sum+ni*(mass*.56f)+base[i]*seed,ni);
}
template<class Point> HD void project_at(int i,Graph graph,const Point* verts,const V* guide,const V* current,V* next,Params p){
    int first=graph.offset[i],len=abs(graph.size[i]);
    V x=current[i],a=guide[i];
    V delta=verts[i].p-x;
    V move{};
    float mass=0,shift=0;
    for(int k=0;k<len;++k){
        int j=graph.neighbors[first+k];
        V y=current[j]-x,b=guide[j];
        float cos=a.dot(b);
        if(cos<=.04f)continue;
        // The bisector of the two target normals is orthogonal to a
        // circular chord. Suppress excessive coupling across sharp edges.
        float w=saturate(cos*1.65f)*reliability(cos,p.angular*.28f);
        float correct=a.dot(y);
        float bent=(a+b).dot(y)/(1.f+cos);
        shift+=w*(correct+p.arc*(bent-correct));
        move=move+y*w;
        mass+=w;
    }
    float inv=1.f/(mass+.00001f);
    V u=a*((shift*inv+p.pin*a.dot(delta))*p.rate);
    // Tangential redistribution is small and never crosses an open edge.
    // Keep its absolute deviation from the original vertex bounded.
    if(graph.size[i]>0){
        V rubber=move*inv+delta*.225f;
        u=u+(rubber-a*rubber.dot(a))*p.tangent;
    }
    V off=u-delta;
    float limit=p.range/p.scale;
    float balance=fminf(1.f,limit*inverse_root(fmaxf(1.e-24f,off.norm2())));
    next[i]=verts[i].p+off*balance;
}
}
