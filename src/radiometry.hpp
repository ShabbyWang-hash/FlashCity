#pragma once
#include "core.hpp"
// A common texture is a nuisance parameter, independent at every sample
// on the local tangent. Eliminate that parameter before combining views.
// Differentiate true pinhole projection and bilinear sensor sampling.
namespace radiometry {
struct Photo {
    const unsigned char* rgb;
    int w,h,stride;
    HD float at(int j)const{
        const unsigned char* t=rgb+3ull*j;
        return t[0]*.299f+t[1]*.587f+t[2]*.114f;
    }
};
struct Pair {float y,g;};
HD Pair sample(Photo photo,V q,V d,Camera c,int i){
    float s=1.f/photo.stride,inv=1.f/q.z;
    float x=q.x*inv,y=q.y*inv;
    float u=(x*c.fx+c.cx)*s-.5f,v=(y*c.fy+c.cy)*s-.5f;
    int a=int(u),b=int(v);
    if(q.z<=0||u<0||v<0||a>=photo.w-1||b>=photo.h-1)return {-1.f,0};
    float h=u-a,t=v-b;
    int j=(i*photo.h+b)*photo.w+a;
    float r=photo.at(j),z=photo.at(j+1),m=photo.at(j+photo.w),n=photo.at(j+photo.w+1);
    float twist=n+r-z-m;
    float dx=(d.x-x*d.z)*s*c.fx*inv,dy=(d.y-y*d.z)*s*c.fy*inv;
    return {r+(z-r)*h+(m-r)*t+twist*t*h,(z-r+t*twist)*dx+(m-r+h*twist)*dy};
}
struct Step {float distance,trust,cost;};
template<int K>
HD Step shift(Photo photo,const Camera* views,const int* ids,V center,V normal,float voxel,
              float stride,float dc,float robust,float noise){
    V a=normal.cross(fabsf(normal.x)>.68f?V{0,1,0}:V{1,0,0}).unit();
    V b=normal.cross(a);
    float Y[K]{},G[K]{},W=0,M=0;
    float yy=0,gg=0,yg=0;
    int active=0;
    // Weighted Welford update. The pairwise differences of both measured
    // intensities and their derivatives are invariant to the common color.
    #pragma unroll 1
    for(int j=0;j<4;++j){
        int id=ids[j];if(id<0)continue;
        Camera c=views[id];V q=c.camera(center);
        V dir=c.center-center;
        float cos=normal.dot(dir)*1.f/sqrtf(fmaxf(1.e-10f,dir.norm2()));
        V dx=c.rotate(a)*(voxel*stride),dy=c.rotate(b)*(voxel*stride);
        V line=c.rotate(normal)*voxel;
        bool valid=true;
        float avg=0,der=0;
        Pair value[K];
        #pragma unroll
        for(int m=0;m<K;++m){
            V v=m==0?q:m==1?q+dx:m==2?q-dx:m==3?q+dy:q-dy;
            Pair t=sample(photo,v,line,c,id);
            valid&=t.y>=0;
            avg+=t.y;der+=t.g;
            value[m]=t;
        }
        if(!valid)continue;
        float compress=(1.f-dc)/K;
        float w=fminf(1.f,1.75f*cos)*fminf(1.f,1.75f*cos);
        if(w<=.015f)continue;
        float gain=w/(W+w),factor=gain*W,error=0,hessian=0,slope=0;
        #pragma unroll
        for(int m=0;m<K;++m){
            float p=value[m].y-avg*compress-Y[m],g=value[m].g-der*compress-G[m];
            error+=p*p;hessian+=g*g;slope+=p*g;
            Y[m]+=p*gain;G[m]+=g*gain;
        }
        float r=1.f/(1.f+error/(K*robust*robust));
        yy+=factor*error;gg+=factor*hessian*r;yg+=factor*slope*r;
        M+=factor;W+=w;++active;
    }
    if(active<2||M<=.001f)return {0,0,0};
    float h=gg+K*M*noise*noise;
    return {-yg/h,gg/h,yy/(K*M)};
}
}
