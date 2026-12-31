#pragma once
#include "core.hpp"
namespace view_design {
// Approximate independent responses at one probe. Only the zero and one
// terms of the probability generating polynomial need to be propagated.
// This recurrence concerns verification cost only, never surface validity.
struct Chance {
    float zero=1,one=0;
    HD void add(float value){
        float p=fminf(1.f,fmaxf(0.f,value));
        one=one*(1.f-p)+zero*p;
        zero*=1.f-p;
    }
    HD float pair()const{return fmaxf(0.f,(1.f-zero)-one);}
    HD float capped()const{return (1.f-zero)+pair();}
};
}
