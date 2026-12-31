#include "contact.hpp"
#include <cassert>
#include <random>
int main(){
    std::mt19937 rng(123041);
    std::uniform_real_distribution<float> val(0.f,1.f);
    auto real=[&](){return val(rng);};
    float worst=0,deriv=0,err=0;
    MomentOptions o;
    o.contact_plane=0;o.contact_fit=1;o.contact_slope=1;o.contact_min=.61f;
    o.contact_rate=1;o.contact_hold=0;
    for(int it=0;it<100000;++it){
        V n=V{real()-.5f,real()-.5f,real()-.5f}.unit();
        V t{real(),real(),real()};
        float f[8];for(auto& v:f)v=(real()-.5)*4.f;
        float d=real()-.5f;
        auto op=contact::project(f,t,n,d,o);
        float e=d,total=0,weight=0;
        unsigned pack=0;
        for(int j=0;j<8;++j){
            f[j]+=op.update(j,f,t,n,d,o);
            e+=f[j]*contact::hat(t,j);
            float a=real(),step=(real()*2.f-1.f)*o.contact_clip;
            total+=a*step;weight+=a;
            pack+=contact::pack(step,a,o.contact_clip);
        }
        worst=std::max(worst,fabsf(e));
        deriv=std::max(deriv,o.contact_min-contact::minimum(f,n));
        float diff=fabsf(contact::unpack(pack,o)-total/weight);
        // At most half a unit of weight and half a unit of biased
        // displacement per contributor. Account for denominator error.
        assert(diff<=16.f*o.contact_clip/(pack&65535u)+4.e-7f);
        err=std::max(err,diff);
    }
    unsigned all=0;
    for(int j=0;j<8;j++)all+=contact::pack(o.contact_clip,1,o.contact_clip);
    assert((all>>16)==64000&&(all&65535u)==64000);
    printf("100000 cells, worst contact %.8f derivative deficit %.8f weighted error %.6f\n",worst,deriv,err);
    assert(worst<4.e-6f&&deriv<4.e-6f);
}
