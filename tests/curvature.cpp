#include "curvature.hpp"
#include <cassert>
#include <random>
int main(){
    std::mt19937 r(241229);
    std::uniform_real_distribution<float> uniform(0.f,1.f);
    float worst=0,worstq=0;
    struct Site {float z,r,w;};
    for(int k=0;k<32000;++k){
        radial::Fit a{},b{},c{};
        std::vector<Site> sample;
        float h=6.f*uniform(r)-3.f,slope=uniform(r)*3.f-1.5f;
        for(int j=0;j<45;++j){
            float x=uniform(r);
            Site p{h+x*slope,x,.15f+uniform(r)*3.f};
            sample.push_back(p);
            a.add(p.z,p.r,p.w);
            c.add(h,p.r,p.w);
        }
        std::shuffle(sample.begin(),sample.end(),r);
        for(auto s:sample)b.add(s.z,s.r,s.w);
        assert(a.w==b.w&&a.h==b.h&&a.u==b.u&&a.uu==b.uu&&a.uh==b.uh);
        worst=std::max(worst,std::abs(c.predict(1.f,.001f,1.2f)-h));
        worstq=std::max(worstq,std::abs(a.predict(1.f,.000001f,1.5f)-h));
    }
    assert(worst<.004f&&worstq<.004f);
    std::cout<<"32000 planar and quadratic patches, reordering exact, maximum error "<<worst<<" "<<worstq<<" voxels\n";
}
