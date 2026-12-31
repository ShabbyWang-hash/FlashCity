#pragma once
#include "core.hpp"
// Greedy verification-view selection. The first term rewards distributing
// attention across a tile. The second term is the log determinant of a
// two-dimensional information matrix on the tangent plane of its ray.
namespace view_design {
struct Direction {float x,y;};
HD Direction tangent(const Camera& cam,V view,V peer,float parallax,float mass){
    V u=(cam.rx-view*cam.rx.dot(view)).unit();
    V v=view.cross(u);
    float x=u.dot(peer),y=v.dot(peer);
    float weight=sqrtf(fmaxf(0.f,mass)/fmaxf(parallax*parallax,x*x+y*y));
    return {x*weight,y*weight};
}
struct Resolution {
    float a=1,b=0,c=1;
    HD float determinant()const{return a*c-b*b;}
    HD float ratio(Direction u)const{
        // det(M + u u^T) / det(M) by the determinant lemma.
        return 1.f+fmaxf(0.f,c*u.x*u.x+a*u.y*u.y-2*b*u.x*u.y)/fmaxf(1.f,determinant());
    }
    HD void add(Direction u){
        a+=u.x*u.x;b+=u.x*u.y;c+=u.y*u.y;
    }
};
struct Choice {
    float utility;int j;
    HD void consider(float val,int id){
        if(val>utility||(val==utility&&id<j)){utility=val;j=id;}
    }
};
HD int tile_id(int view,int w,int h,int stride,int x,int y){
    int nx=(w+stride-1)/stride,ny=(h+stride-1)/stride;
    return (view*ny+y/stride)*nx+x/stride;
}
}
