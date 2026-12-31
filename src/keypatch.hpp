#pragma once
#include "core.hpp"
// Refine measured feature locations before eliminating tracks. A patch is
// mapped to a second camera on a tangent plane facing the ray bisector.
// Offsets are relative to measured pixels, never the fitted 3D coordinate.
namespace keypatch {
using Setting=KeyPatchOptions;
struct Patch {
    float x,y;
    int cam,first,last;
    V u,v,look; // Pixel Jacobian rows in world units and viewing direction.
};
struct Image {
    const unsigned char* rgb;
    int w,h;
    HD float value(int j)const{
        const unsigned char* p=rgb+3ull*j;
        return p[0]*.299f+p[1]*.587f+p[2]*.114f;
    }
    HD V sample(int i,float u,float v)const{
        float x=u-.5f,y=v-.5f;
        if(x<0||x>=w-1||y<0||y>=h-1)return {0,0,-1};
        int a=int(x),b=int(y),j=(i*h+b)*w+a;
        float A=value(j),B=value(j+1),C=value(j+w),D=value(j+w+1);
        float d=x-a,e=y-b,r=A+D-B-C;
        return {B-A+e*r,C-A+d*r,A+d*(B-A)+e*(C-A)+d*e*r};
    }
};
struct Estimate { float x,y,w; };
struct Warp {
    float a,b,c,d;
    HD bool set(const Patch& i,const Patch& j){
        V n=i.look+j.look;
        V u=i.v.cross(n),v=n.cross(i.u);
        float det=i.u.dot(u);
        if(fabsf(det)<1.e-15f)return false;
        float inv=1.f/det;
        a=j.u.dot(u)*inv;b=j.u.dot(v)*inv;
        c=j.v.dot(u)*inv;d=j.v.dot(v)*inv;
        float area=a*d-b*c;
        return area>.33f && area<3.f && a*a+b*b+c*c+d*d<area*3.3f;
    }
};
// Four centered variables (two spatial derivatives, intensity, target).
// Eliminate the mean, normalize contrast, then remove gradient components
// parallel to the patch brightness vector. This is the derivative of ZNCC.
struct Stats {
    float xy,xz,xt,yz,yt,zt,xx,yy,zz,tt;
    float x,y,z,t;
    HD void add(V a,float b){
        x+=a.x;y+=a.y;z+=a.z;t+=b;
        xy+=a.x*a.y;xz+=a.x*a.z;xt+=a.x*b;
        yz+=a.y*a.z;yt+=a.y*b;zt+=a.z*b;
        xx+=a.x*a.x;yy+=a.y*a.y;zz+=a.z*a.z;tt+=b*b;
    }
    HD Estimate solve(int n,const Setting& cfg)const{
        float m=1.f/n,v=zz-z*z*m,r=tt-t*t*m;
        if(v<n*9.f||r<n*9.f||r>v*9.f||v>r*9.f)return {};
        float inv=1.f/v,scale=sqrtf(v/r),s=zt-z*t*m;
        float sim=scale*s*inv;
        if(sim<.22f)return {};
        float u=xz-x*z*m,w=yz-y*z*m;
        float h=xx-x*x*m-u*u*inv,j=yy-y*y*m-w*w*inv,k=xy-x*y*m-u*w*inv;
        float p=scale*(xt-x*t*m-s*u*inv),q=scale*(yt-y*t*m-s*w*inv);
        float reg=n*cfg.noise*cfg.noise,det=h*j-k*k;
        if(det<=0)return {};
        h+=reg;j+=reg;
        float zeta=1.f/(h*j-k*k);
        return {(p*j-q*k)*zeta,(q*h-p*k)*zeta,
                fmaxf(.00001f,sim-cfg.cut)*det*zeta/(1.f-cfg.cut)};
    }
};
HD Estimate correlate(Image image,const Patch& src,const Patch& dst,const Setting& cfg){
    Warp w;
    if(!w.set(src,dst))return {};
    float x=0,y=0,weight=0;
    int r=cfg.radius;
    for(int it=0;it<cfg.passes;++it){
        Stats stats{};
        for(int j=-r;j<=r;++j)for(int i=-r;i<=r;++i){
            float dx=i*cfg.step,dy=j*cfg.step;
            V a=image.sample(src.cam,src.x+dx+x,src.y+dy+y);
            V b=image.sample(dst.cam,dst.x+w.a*dx+w.b*dy,dst.y+w.c*dx+w.d*dy);
            if(a.z<0||b.z<0)return {};
            stats.add(a,b.z);
        }
        Estimate d=stats.solve((r*2+1)*(r*2+1),cfg);
        if(!d.w)return {};
        x+=d.x;y+=d.y;weight=d.w;
        if(x*x+y*y>cfg.limit*cfg.limit)return {};
    }
    float reg=1.f/(1.f+(x*x+y*y)/(cfg.loss*cfg.loss));
    return {x,y,weight*reg};
}
HD Estimate refine(Image image,const Patch* points,int i,const Setting& cfg){
    Patch q=points[i];
    int pick[5]={};
    float score[5]={};
    for(int j=q.first;j<q.last;++j){
        if(i==j)continue;
        float v=q.look.dot(points[j].look)-cfg.angle;
        int id=j;
        for(int k=0;k<cfg.neighbors&&v>0;++k)if(v>score[k]){
            float tmp=score[k];score[k]=v;v=tmp;
            int a=pick[k];pick[k]=id;id=a;
        }
    }
    float x=0,y=0,z=0;
    for(int k=0;k<cfg.neighbors;++k){
        if(score[k]<=0)continue;
        Estimate d=correlate(image,q,points[pick[k]],cfg);
        x+=d.x*d.w;y+=d.y*d.w;z+=d.w;
    }
    float f=cfg.gain/(.037f+z);
    return {x*f,y*f,z};
}
void calculate(const Scene& s,const unsigned char* photo,Setting cfg,
               const vector<Patch>& p,vector<Estimate>& estimates);
}
