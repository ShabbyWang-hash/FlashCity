#include "scene.cpp"
#include <random>
#include <cassert>
int main(){
    using namespace tracks_lsq;
    std::mt19937 rng(552);std::normal_distribution<float> n;
    auto sample=[&](){return V{n(rng),n(rng),n(rng)};};
    for(int trial=0;trial<50;++trial){
        vector<gauge::Anchor> obs;
        gauge::Motion m{sample(),sample(),n(rng)};
        for(int j=0;j<40;++j){
            V a=sample();obs.push_back({a,m(a),.1f+std::abs(n(rng))});
        }
        auto fit=gauge::estimate(obs,.72f);
        assert((m.shift-fit.shift).norm()<5.e-6);
        assert((m.spin-fit.spin).norm()<5.e-6);
        assert(std::abs(fit.scale-m.scale)<5.e-6);
        V origin=sample();
        for(int k=0;k<150;++k){
            Camera c{};
            c.center=sample();c.rz=sample().unit();c.ry=c.rz.cross(sample()).unit();c.rx=c.ry.cross(c.rz);
            float x=.4f*n(rng),y=.4f*n(rng),r=.3f+std::abs(n(rng));
            V p=c.center+c.unrotate({x,y,1})*(1.f/r);
            X state(2);
            gauge::remove(state.front(),c,origin,m,1);
            auto a=(c.rx-c.rz*x)*r;
            auto b=(c.ry-c.rz*y)*r;
            Row row{a,b,x,y,0,r,0,0,1,0};
            float u,v;row.evaluate(state,u,v);
            // Moving cameras and points by the same similarity must
            // leave the two linearized observations unchanged.
            assert(std::abs(u-a.dot(m(p-origin)))<4.e-5);
            assert(std::abs(v-b.dot(m(p-origin)))<4.e-5);
        }
    }
}
