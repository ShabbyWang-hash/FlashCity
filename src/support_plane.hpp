#pragma once
#include "core.hpp"
// Coordinate chart for a dominant level surface. Drop the largest
// vertical component, bounding the distortion of projected intervals.
namespace pavement {
struct Options2D {
    int radius=0,views=1,join=1;
    float band=.31f,hit=.08f,through=.85f,shift=0.f,clip=1.43f;
};
struct Frame {
    V up;
    float height,dx;
    int x0,y0,width,height2,axis;
    HD float a(V p)const{return axis==0?p.y:p.x;}
    HD float b(V p)const{return axis==2?p.y:p.z;}
    HD int index(V p)const{
        int x=int(floorf(a(p)/dx))-x0;
        int y=int(floorf(b(p)/dx))-y0;
        return unsigned(x)<unsigned(width)&&unsigned(y)<unsigned(height2)?y*width+x:-1;
    }
    HD float elevation(V p)const{return up.dot(p)-height;}
    // An early ray termination does not contradict the plane. Only a
    // confirmed return beyond its intersection demonstrates free space.
    HD int classify(V c,V ray,float z,float near,float far,float min_cos,const Options2D& o,int& id)const{
        float cosine=-ray.dot(up),h=elevation(c);
        if(cosine<min_cos||h<=0.f)return 0;
        float dist=h/cosine;
        if(!(dist>near&&dist<far))return 0;
        float d=h-cosine*z;
        if(d>o.band*dx)return 0;
        id=index(c+ray*dist);
        if(id<0)return 0;
        return d>=-o.band*dx?1:d<-(o.band+.65f)*dx?-1:0;
    }
};
HD int axis(V n){
    float a=fabsf(n.x),b=fabsf(n.y),c=fabsf(n.z);
    return c>=a&&c>=b?2:b>=a?1:0;
}
HD bool trust(int cameras,int beyond,int local,int balance,const Options2D& o){
    if(cameras<o.views||beyond>o.through*(cameras+.45f))return false;
    return local>0||balance>0;
}
HD float join(float field,float height,int how){
    if(how==0)return field;
    if(how==1)return fminf(field,height);
    // At a supported street crossing, preserve material above the
    // ground and remove weak depressions underneath it.
    float q=fminf(field,height);
    if(how==2&&height<0.f)return height;
    return q;
}
}
