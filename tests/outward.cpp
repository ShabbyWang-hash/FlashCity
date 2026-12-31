#include "outward.hpp"
#include <cassert>
#include <random>
int main(){
    std::mt19937 rng(5676);
    std::uniform_real_distribution<float> value(-1,1);
    for(int trial=0;trial<500;++trial){
        V u=V{value(rng),value(rng),value(rng)}.unit();
        V v=u.cross({value(rng),value(rng),value(rng)}).unit();
        V d=V{value(rng),value(rng),value(rng)}*138.f;
        vector<Camera> outer,inner,strip,rect;
        for(int i=0;i<100;++i){
            float a=6.2831853f*i/100.f;
            V radial=(u*cosf(a)+v*sinf(a)).unit();
            Camera c{};
            c.center=radial*(4.f+.3f*value(rng))+d;
            c.rz=radial;
            inner.push_back(c);
            c.rz=radial*(-1.f);
            outer.push_back(c);
            if(i%10==2)c.rz=radial;
            rect.push_back(c);
            c.rz=u;strip.push_back(c);
        }
        assert(layout::outward(inner)>.9999);
        assert(layout::outward(outer)==0.);
        assert(std::abs(layout::outward(rect)-.1)<.0001);
        assert(layout::outward(strip)<1.e-5);
        std::shuffle(rect.begin(),rect.end(),rng);
        assert(std::abs(layout::outward(rect)-.1)<.0001);
        for(auto& c:rect)c.center=d;
        assert(layout::outward(rect)==0.);
    }
    assert(layout::outward({})==0.);
    puts("Outward, inward, mixed, permuted, forward and stationary trajectories passed");
}
