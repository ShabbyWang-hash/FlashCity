#pragma once
#include "core.hpp"
// Count distinct cameras at the candidate and over a local tangent disk.
// A camera that contributes to seven sites remains one vote. A second,
// thicker neighborhood controls accidental support around a weak site.
namespace vicinity {
HD int pop(unsigned word){
#ifdef __CUDA_ARCH__
    return __popc(word);
#else
    return __builtin_popcount(word);
#endif
}
HD float clip(float x){return fminf(1.f,fmaxf(0.f,x));}
HD float sq(float x){return x*x;}
struct Test{
    unsigned disk,inner,total;
    float mass,offset;
    V direction;
    HD void insert(unsigned cameras,V view,V difference,float weight,V normal,const MomentOptions& o){
        float r2=difference.norm2();
        float z=normal.dot(difference);
        total|=cameras;
        if(r2>sq(o.vicinity_radius)||fabsf(z)>o.vicinity_band)return;
        disk|=cameras;
        if(r2<sq(o.vicinity_radius*.61f))inner|=cameras;
        float w=weight/(1.f+.68f*r2);
        mass+=w;
        direction=direction+view*w;
        offset+=z*w;
    }
    template<class Plane>
    HD void score(unsigned center,float strength,Plane& p,const MomentOptions& o)const{
        float support=pop(disk);
        if(support<2.f||mass<=0.f){
            p.quality*=1.f-o.vicinity_cut;
            return;
        }
        float shared=clip((support-1.f)/(o.vicinity_views-1.f));
        float local=clip(.42f*pop(inner)+.16f*(pop(center)-1));
        float rate=(support+.75f)/(pop(total)+.75f);
        V eye=direction*(1.f/mass);
        float spread=clip((1.f-eye.norm2())/sq(o.vicinity_angle));
        float facing=clip((p.n.dot(eye)-.05f)/.52f);
        float concentration=clip(rate/o.vicinity_focus);
        float radius=clip((mass-.65f)/o.vicinity_weight);
        float support_score=shared*local*spread*facing*concentration*radius;
        // The camera mask may alias observations 32 indices apart.
        // Use the conservative distinct count to limit the confidence floor.
        float base=clip(strength*.58f);
        float score=support_score*support_score*base;
        float prev=p.quality;
        p.quality*=1.f-o.vicinity_cut*(1.f-clip(2.f*support_score));
        float trusted=(prev+o.strength*.004f)/(prev+o.strength*(o.vicinity_air+.004f));
        float floor=o.vicinity_gain*o.strength*score*trusted;
        p.quality=fmaxf(p.quality,floor);
        float move=o.vicinity_move*score;
        p.delta+=(offset/mass-p.delta)*move;
    }
};
}
