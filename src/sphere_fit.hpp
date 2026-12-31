#pragma once
#include "core.hpp"
// Local algebraic sphere from position and normal moments. Store positions
// relative to a cell, in units of that cell's width. Shift both mixed moments
// when a bin is moved. For consistently oriented data on a sphere,
// n = (p - c) / R gives cov(n,p) / var(p) = 1/R. A plane has zero covariance.
namespace sphere_fit {
HD float square(float v){return v*v;}
HD float clamp01(float v){return fminf(1.f,fmaxf(v,0.f));}
struct Sum {
    V p,n;
    float m,pp,np;
    HD void record(V x,V g,float area) {
        m+=area;
        p=p+x*area;
        n=n+g*area;
        pp+=area*x.norm2();
        np+=area*g.dot(x);
    }
    // y = scale * x + shift, g is unchanged.
    HD void merge(Sum other,V shift,float scale,float weight){
        V scaled=other.p*scale;
        p=p+(scaled+shift*other.m)*weight;
        n=n+other.n*weight;
        m+=other.m*weight;
        pp+=(other.pp*scale*scale+shift.dot(scaled*2.f+shift*other.m))*weight;
        np+=(other.np*scale+shift.dot(other.n))*weight;
    }
};
struct Options {
    float bend,lim,minimum,offset,confidence,angle,penalty,band;
};
struct Field {
    float distance;
    float weight;
    V normal;
};
HD Field estimate(Sum s,float spacing,Options o){
    if(s.m<1.e-6f)return {};
    float inv=1.f/s.m;
    V mean=s.p*inv,dir=s.n*inv;
    float n2=dir.norm2();
    if(n2<=square(o.angle))return {};
    float variance=fmaxf(0.f,s.pp*inv-mean.norm2());
    float cov=s.np*inv-mean.dot(dir);
    float k=o.bend*cov/(variance+.012f);
    k=fminf(o.lim,fmaxf(-o.lim,k));
    V grad=dir-mean*k;
    float mag=sqrtf(grad.norm2());
    if(mag<.22f)return {};
    float dist=(.5f*k*(mean.norm2()-variance)-mean.dot(dir))/mag;
    V normal=grad*(1.f/mag);
    // The center can lie far from all samples and still be surrounded.
    // Penalize tangential extrapolation, not the radius of the hole.
    float side=fmaxf(0.f,mean.norm2()-square(mean.dot(normal)));
    float span=side/(.12f+variance);
    float score=s.m*clamp01((n2-square(o.angle))/(1.f-square(o.angle)))/(1.f+o.penalty*span*span);
    return {dist*spacing,score,normal};
}
HD Field combine(Field fine,Field coarse,Options o){
    if(fine.weight<=0)return coarse;
    if(coarse.weight<=0)return fine;
    float measured=clamp01((fine.weight-o.minimum)/(o.confidence-o.minimum));
    float smooth=measured*measured*(3.f-2.f*measured);
    float align=clamp01(1.f-o.offset*(1.f-fine.normal.dot(coarse.normal)));
    float amount=align*(1.f-smooth);
    float w=amount*coarse.weight/(amount*coarse.weight+fine.weight);
    return {fine.distance+(coarse.distance-fine.distance)*w,
            fmaxf(fine.weight,coarse.weight*align),
            (fine.normal*(1.f-w)+coarse.normal*w).unit()};
}
struct Bins {
    int nx,ny,nz;
    Sum* data;
    HD int at(int x,int y,int z)const{return x+nx*(y+ny*z);}
    HD bool inside(int x,int y,int z)const{
        return unsigned(x)<unsigned(nx)&&unsigned(y)<unsigned(ny)&&unsigned(z)<unsigned(nz);
    }
    HD int size()const{return nx*ny*nz;}
    // Trilinear interpolation of the integrals of a distribution. The
    // distinction from trilinear interpolation of distances matters near a rim.
    HD Sum query(V x)const{
        int a=int(floorf(x.x)),b=int(floorf(x.y)),c=int(floorf(x.z));
        Sum out{};
        for(int t=0;t<8;++t){
            int i=a+(t&1),j=b+((t>>1)&1),k=c+(t>>2);
            if(!inside(i,j,k))continue;
            V d=V{float(i),float(j),float(k)}-x;
            float w=(1.f-fabsf(d.x))*(1.f-fabsf(d.y))*(1.f-fabsf(d.z));
            out.merge(data[at(i,j,k)],d,1.f,w);
        }
        return out;
    }
    HD Sum blur(int i,int k)const{
        int width=k==0?1:k==1?nx:nx*ny;
        int count=k==0?nx:k==1?ny:nz;
        int j=(i/width)%count;
        Sum s{};
        for(int a=-2;a<=2;++a)if(j+a>=0&&j+a<count){
            V d{float(k==0?a:0),float(k==1?a:0),float(k==2?a:0)};
            s.merge(data[i+a*width],d,1.f,!a?.375f:abs(a)==1?.25f:.0625f);
        }
        return s;
    }
};
}
