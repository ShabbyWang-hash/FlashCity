#include "neighborhood.hpp"
#include <cassert>
#include <random>
struct Plane {V n;float delta,quality;};
int main(){
    MomentOptions o;
    o.strength=.2f;o.vicinity_gain=3;o.vicinity_air=0;o.vicinity_move=1;
    o.vicinity_angle=.2f;o.vicinity_views=5;
    V n{0,0,1};
    for(int rep=1;rep<=256;rep++){
        // Multiple nearby samples from one camera must not increase the score.
        vicinity::Test a{};
        for(int i=0;i<rep;i++)a.insert(1,{0,0,1},{float(i%4)*.19f,0,0},1.f,n,o);
        Plane p{n,.07f,.03f};
        a.score(1,4,p,o);
        assert(p.quality==.03f&&p.delta==.07f);
    }
    auto test=[&](float elevation,float z,float cosine){
        vicinity::Test t{};
        Plane p{n,.07f,.03f};
        for(int i=0;i<8;++i){
            float a=i*.785398f,side=sqrtf(1.f-cosine*cosine);
            t.insert(1u<<i,{cosf(a)*side,sinf(a)*side,cosine},{elevation*cosf(a),elevation*sinf(a),z},2.f,n,o);
        }
        t.score(1,4,p,o);
        return p;
    };
    auto best=test(.6f,.18f,.84f);
    assert(best.quality>.59f&&std::abs(best.delta-.18f)<1.e-5f);
    for(auto q:{test(.6f,.9f,.84f),test(.6f,.1f,-.84f),test(1.6f,.01f,.84f),test(.6f,.1f,1.f)})
        assert(q.quality==.03f&&q.delta==.07f);
    std::puts("Camera count, footprint, facing, offset and angular tests passed");
}
