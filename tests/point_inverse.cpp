#include "scene.cpp"
#include <random>
#include <cassert>
int main(){
    using namespace tracks_lsq;
    std::mt19937 g(16);
    std::normal_distribution<double> noise;
    for(float scale:{.001f,1.f,100.f}){
        for(float angle:{0.f,.00001f,.001f,.1f,1.f}){
            for(int i=0;i<100;++i){
                PointInverse t{};
                V dir{float(noise(g)),float(noise(g)),float(noise(g))};
                dir=dir.unit();
                V x=dir.cross({0,0,1}).unit(),y=dir.cross(x);
                for(int j=0;j<20;++j){
                    t.add((x+dir*float(noise(g)*angle))*scale,.8);
                    t.add((y+dir*float(noise(g)*angle))*scale,.6);
                }
                double pin=1.e-6;
                auto inv=t.inverse(pin);
                double d=std::max(1.e-8,(t.xx+t.yy+t.zz)*pin);
                t.xx+=d;t.yy+=d;t.zz+=d;
                XYZ v{noise(g),noise(g),noise(g)};
                auto h=inv.apply(t.apply(v));
                assert(std::abs(h.x-v.x)+std::abs(h.y-v.y)+std::abs(h.z-v.z)<2.e-6);
            }
        }
    }
}
