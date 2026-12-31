#pragma once
#include "core.hpp"
// Find a centered peak in the distribution of signed ray residuals.
// With unit support, integral (1-x*x)^2 = 16/15. Its second moment
// is 16/105, so the signed kernel has zero DC and zero first moment.
// A locally constant or linear density of stray hits has zero response.
// This is a measure of repeatability, not a calibrated probability.
namespace returns {
HD float unit(float a){return fmaxf(0.f,fminf(1.f,a));}
HD float square(float a){return a*a;}
HD float kernel(float x){
    if(fabsf(x)>=1.f)return 0.f;
    float t=x*x;
    return square(1.f-t)*(1.f-7.f*t);
}
struct Peak {
    float total=0,energy=0,sum=0;
    HD void observe(float error,float radius,float certainty){
        float k=kernel(error/radius)*certainty;
        total+=k;energy+=k*k;
        sum+=fmaxf(0.f,k);
    }
    // Shape, independent return count, air and frontality. A narrow peak
    // from one camera alone never suffices. When neighboring depths fall
    // in the negative lobes they become evidence against a single sheet.
    HD float signal(float free,float coherence,float face,const MomentOptions& o)const{
        float x=total-o.return_air*free;
        if(x<=0.f)return 0.f;
        float count=x*x/(energy+.00001f);
        float views=unit((count-1.f)/o.return_views);
        float separation=unit(coherence/o.return_span);
        float peak=unit((x-.14f)/o.return_mass);
        float clean=unit(total/(.001f+sum));
        return views*separation*peak*clean*unit(face/o.return_face);
    }
    HD float update(float free,V direction,float hits,float w2,float face,const MomentOptions& o)const{
        float spread=sqrtf(fmaxf(0.f,hits*hits-direction.norm2())/fmaxf(.00001f,hits*hits-w2));
        return signal(free,spread,face,o);
    }
};
}
