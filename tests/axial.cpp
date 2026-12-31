#include "axial.hpp"
#include <cassert>
#include <random>
struct Synthetic {
    V a,b,c;
    V adj(V n)const{return b.cross(c)*n.x+c.cross(a)*n.y+a.cross(b)*n.z;}
};
int main(){
    std::mt19937 r(20261230);
    std::normal_distribution<float> unit;
    auto draw=[&](){return V{unit(r),unit(r),unit(r)}.unit();};
    double angle=0,old=0;
    float worst=0;
    int count=0;
    for(int i=0;i<30000;i++){
        V n=draw(),ray=draw();
        if(n.dot(ray)<0)ray=ray*(-1.f);
        if(n.dot(ray)<.16f)continue;
        float gain=.92f;
        auto cov=[&](V p){return (p-n*p.dot(n))+axial::tensor(ray,p,gain)*.28f;};
        Synthetic sample{cov({1,0,0}),cov({0,1,0}),cov({0,0,1})};
        V a=axial::normal(sample,ray,gain),b=axial::normal(sample,ray,0);
        assert(fabsf(n.dot(axial::tensor(ray,n,gain))-axial::scale(ray,n,gain))<.00001f);
        assert(a.dot(ray)>.01f&&a.norm2()>.99f);
        float err=a.cross(n).norm();
        worst=std::max(worst,err);angle+=err;old+=b.cross(n).norm();count++;
    }
    printf("%d analytical planes. Mean sine error %.6f -> %.6f, maximum %.6f\n",count,old/count,angle/count,worst);
    assert(angle<old*.01);
    assert(axial::normal(Synthetic{},V{},1.f).norm2()==0.f);
}
