#pragma once
#include "core.hpp"
// A discounted random walk on a measured tangent chart. Its value is the
// probability of reaching a measured cell before exiting or being killed
// by a free-space witness. Additional channels transport attributes of the
// first accepted observation with the same nonnegative coefficients.
namespace reach {
HD float cap(float x){return fminf(1.f,fmaxf(0.f,x));}
struct Evidence {
    float hits=0,beyond=0,visible=0;
    HD void add(float e,float w,float cosine,float spread,float tolerance){
        // e positive when the return lies beyond the tangent plane.
        if(e < -tolerance)return;
        float r=e/spread;
        hits+=w/(1.f+r*r);
        beyond+=w*cap((e-tolerance)/fmaxf(.25f,spread*1.35f));
        visible+=cosine;
    }
    HD float permeability(float veto)const{
        float x=veto*beyond/(1.f+hits);
        return 1.f/(1.f+x*x);
    }
    HD float sight(float scale)const{return cap(visible/scale);}
    // One pooled observation per grid cell. Missing rays are uninformative.
    HD float positive()const{return hits/(1.f+hits+beyond);}
    HD float negative()const{return beyond/(1.f+hits+beyond);}
};
HD float agreement(float positive,float negative,float exponent){
    return powf((.5f+positive)/(1.f+positive+negative),exponent);
}
struct Rule {
    float terminate,continue_to_neighbor;
    HD Rule(float contact,float visible,float survival,float discount,float occlusion){
        float keep=cap(survival)*(1.f-occlusion*(1.f-cap(visible)));
        terminate=keep*cap(contact);
        continue_to_neighbor=discount*keep*(1.f-cap(contact));
    }
    HD float prob(float average)const{
        return cap(terminate+continue_to_neighbor*average);
    }
};
struct Value {
    float p,d;
    V color;
    HD void add(const Value& value,float w){
        p+=value.p*w;
        d+=value.d*w;
        color=color+value.color*w;
    }
    HD Value update(Rule rule,float h,V rgb)const{
        return {rule.prob(p),rule.terminate*h+rule.continue_to_neighbor*d,
                rgb*rule.terminate+color*rule.continue_to_neighbor};
    }
};
HD float kernel(int x,int y){return x&&y ? .05f : (x||y ? .2f : 0.f);}
}
