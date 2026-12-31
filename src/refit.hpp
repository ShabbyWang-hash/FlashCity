#pragma once
#include "core.hpp"
// Transport sparse proposals into the same geometry as the corrected rays.
// Given only two observations the displacement parallel to the rays is
// weakly constrained. A trace-relative ridge makes the prior mean zero.
namespace refit {
struct Correction {
    double xx=0,xy=0,xz=0,yy=0,yz=0,zz=0,bx=0,by=0,bz=0;
    float nearest=1.e30f;
    int observations=0;
    void add(V a,double b,double w){
        double x=w*a.x,y=w*a.y,z=w*a.z;
        xx+=x*a.x;xy+=x*a.y;xz+=x*a.z;
        yy+=y*a.y;yz+=y*a.z;zz+=z*a.z;
        bx+=x*b;by+=y*b;bz+=z*b;
    }
    void observe(const Camera& c,V p,V target,const Film& f,int w,int h,float gain,float limit,float weight){
        V a=c.camera(p);
        if(!(a.z>1.e-6f))return;
        float inv=1.f/a.z;
        float x=a.x*inv,y=a.y*inv;
        float u=x*c.fx+c.cx,v=y*c.fy+c.cy;
        float r=u*(2.f/w)-1.f,t=v*(2.f/h)-1.f;
        if(std::abs(r)>1.2f||std::abs(t)>1.2f)return;
        float b[10]={1,r,t,r*t,r*r-.25f,t*t-.25f,r*r*r,t*t*t,r*r*t,r*t*t};
        float dx=0,dy=0;
        for(int k=0;k<10;++k){dx+=f.x[k]*b[k];dy+=f.y[k]*b[k];}
        float scale=gain*std::min(1.f,limit/std::sqrt(1.e-10f+dx*dx+dy*dy));
        add((c.rx-c.rz*x)*(c.fx*inv),target.x-u-dx*scale,weight);
        add((c.ry-c.rz*y)*(c.fy*inv),target.y-v-dy*scale,weight);
        nearest=std::min(nearest,a.z);
        ++observations;
    }
    V delta(float pin)const{
        if(observations<2)return {};
        double d=(xx+yy+zz)*pin;
        double a=xx+d,b=yy+d,c=zz+d;
        double u=b*c-yz*yz,v=yz*xz-xy*c,w=xy*yz-b*xz;
        double s=a*c-xz*xz,t=xy*xz-a*yz,k=a*b-xy*xy;
        double det=a*u+xy*v+xz*w;
        if(!(det>0))return {};
        V change{float((u*bx+v*by+w*bz)/det),float((v*bx+s*by+t*bz)/det),float((w*bx+t*by+k*bz)/det)};
        return change.norm2()<.01f*nearest*nearest?change:V{};
    }
};
}
