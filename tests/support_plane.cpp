#include "support_plane.hpp"
#include <cassert>
#include <random>
int main(){
    using namespace pavement;
    std::mt19937 rng(86819u);std::normal_distribution<float> noise;
    Options2D rule{};
    for(int i=0;i<60000;i++){
        V u=V{noise(rng),noise(rng),noise(rng)}.unit();
        int z=axis(u);
        Frame f{u,.3f,.025f,-1000,-1000,2000,2000,z};
        V d=V{noise(rng),noise(rng),noise(rng)};
        V pt=d-u*f.elevation(d),c=u*3.f+pt;
        V ray=(pt-c)*(1.f/2);
        int j=-1;
        assert(f.classify(c,ray,2,.1,3,.15,rule,j)==1&&j>=0);
        assert(f.classify(c,ray,1,.1,3,.15,rule,j)==0);
        assert(f.classify(c,ray,2.6,.1,3,.15,rule,j)==-1);
        assert(f.classify(c,ray*(-1),2,.1,3,.15,rule,j)==0);
        assert(fabsf(f.elevation(pt))<3.e-6f);
        float projected=f.a(d)*f.a(d)+f.b(d)*f.b(d);
        assert(projected<=d.norm2()+.0002f);
        V t=pt-u*.3f;
        assert(3.f*(f.a(t)*f.a(t)+f.b(t)*f.b(t))+.0001f>=t.norm2());
        assert(join(-1,.5,1)==-1&&join(1,-.1f,1)==-.1f);
    }
    assert(trust(1,0,0,1,rule)&&trust(1,0,1,0,rule));
    assert(!trust(0,0,1,0,rule)&&!trust(1,0,0,0,rule)&&!trust(1,3,1,1,rule));
    std::cout<<"60000 rotated support planes, near hits, occluders and free-space checks passed\n";
}
