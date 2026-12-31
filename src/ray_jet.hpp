#pragma once
#include "core.hpp"
// Fit a height and a 2-D tilt to subpixel samples from multiple axial depth maps.
// Depth noise moves a sample both across and along an oblique surface. Regressing
// height on the measured tangent coordinates therefore produces correlated
// errors. The tangent position at the predicted plane depends on pixel and
// pose alone. Use it as an instrument on the left of the normal equations.
namespace rayjet {
struct Chart {
    V x,y;
    HD static Chart make(V n){
        float s=n.z>=0.f?1.f:-1.f;
        float t=-1.f/(s+n.z),b=t*n.x*n.y;
        return {{1.f+s*n.x*n.x*t,s*b,-s*n.x},{b,s+n.y*n.y*t,-n.y}};
    }
};
struct Answer {
    float dx,dy,d,confidence;
};
struct Fit {
    float w=0,X=0,Y=0,U=0,W=0,Z=0,xx=0,xy=0,yx=0,yy=0,xz=0,yz=0;
    HD void add(float x,float y,float u,float v,float z,float c){
        float a=c*x,b=c*y;
        w+=c;X+=a;Y+=b;U+=c*u;W+=c*v;Z+=c*z;
        xx+=a*u;xy+=a*v;yx+=b*u;yy+=b*v;
        xz+=a*z;yz+=b*z;
    }
    HD Answer solve(float ridge,float target)const{
        if(!(w>.0001f))return {};
        float h=1.f/w;
        float a=xx-X*U*h,b=xy-X*W*h,c=yx-Y*U*h,d=yy-Y*W*h;
        float r=xz-X*Z*h,s=yz-Y*Z*h;
        // Check the symmetric part before using the oblique 2x2 system.
        float t=.5f*(b+c),det=a*d-t*t;
        float gap=det/fmaxf(.0001f,a+d);
        if(!(a>0&&d>0&&gap>.00001f))return {};
        float reg=ridge*(.5f+w);
        a+=reg;d+=reg;
        float inv=1.f/(a*d-b*c);
        float x=(d*r-b*s)*inv,y=(a*s-c*r)*inv;
        float z=(Z-x*U-y*W)*h;
        return {x,y,z,gap/(gap+target)};
    }
    // p is the query point, q its image coordinate, look = camera - p.
    // h is the signed error in voxels of the actual measured return.
    HD void tap(Chart basis,V normal,V ray,V look,float inv_dx,float depth,float weight,const MomentOptions& o){
        float a=-ray.dot(normal);
        if(a<.14f||!(weight>.00001f))return;
        V sample=(look+ray*depth)*inv_dx;
        float h=normal.dot(sample);
        V instrument=sample+ray*(h/a);
        float r=instrument.norm2()/(o.jet_span*o.jet_span);
        if(r>=1.f)return;
        float e=h/o.jet_band;
        float c=weight*(1.f-r)*(1.f-r)/(1.f+e*e);
        V left=sample+(instrument-sample)*o.jet_exog;
        add(left.dot(basis.x),left.dot(basis.y),sample.dot(basis.x),sample.dot(basis.y),h,c);
    }
    template<class Plane> HD void update(Plane& f,Chart basis,V n,float old,float effective,const MomentOptions& o)const{
        auto q=solve(o.jet_ridge,o.jet_flat);
        if(!(q.confidence>0&&effective>1.f))return;
        float gate=q.confidence*fminf(1.f,(effective-1.f)/o.jet_views);
        float a=q.dx*q.dx+q.dy*q.dy;
        float tilt=gate*o.jet_tilt/sqrtf(1.f+a/(o.jet_limit*o.jet_limit));
        V final_n=(f.n-(basis.x*q.dx+basis.y*q.dy)*tilt).unit();
        float h=old+q.d-f.delta;
        f.delta=(f.delta+gate*o.jet_step*fminf(.55f,fmaxf(-.55f,h)))*fmaxf(0.f,final_n.dot(n));
        f.n=final_n;
    }
    template<class Maps> HD void measure(Chart basis,V n,V look,float inv_dx,Camera c,int v,Maps m,
                                         int x,int y,float z,float w,float cosine,const MomentOptions& o){
        float u=(x+.5f)*m.step,t=(y+.5f)*m.step;
        tap(basis,n,c.ray(u,t),look,inv_dx,z,w,o);
        if(o.jet==1||w<.08f)return;
        // Balance the extra pixel reads across cameras. They refine the
        // plane only and can never increase its independent view count.
        unsigned b=unsigned(v)*2654435761u;
        int dx=(b>>30)&1,dy=1-dx;
        int jump=(b&0x80000000u)?o.jet_jump:-o.jet_jump;
        for(int j=0;j<o.jet-1;++j){
            int sign=j&1?-jump:jump;
            int px=x+sign*(j<2?dx:dy),py=y+sign*(j<2?dy:dx);
            if(unsigned(px)>=unsigned(m.w)||unsigned(py)>=unsigned(m.h))continue;
            int i=(v*m.h+py)*m.w+px;
            float d=m.z[i];
            if(!(d>m.zmin&&d<m.zmax))continue;
            float m0=fminf(1.f,fmaxf(0.f,m.conf[i]*.66f))*(.15f+.85f*cosine);
            float a=fminf(w,m0)*o.jet_side;
            tap(basis,n,c.ray((px+.5f)*m.step,(py+.5f)*m.step),look,inv_dx,d,a,o);
        }
    }
};
}
