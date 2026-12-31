#include "projective.hpp"
#include <random>
#include <cassert>
#include <cstdio>
int main(){
    std::mt19937 r(1278);
    std::uniform_real_distribution<float> u(-2,2);
    auto draw=[&](){return V{u(r),u(r),u(r)};};
    float worst=0;
    for(int test=0;test<15000;++test){
        V x=draw(),y=draw(),z=draw(),k=draw(),t=draw(),p=draw();
        float d=u(r);
        float mean=(x.x+y.y+z.z)/3,scale=mean-d;
        V expected=V{x.dot(p),y.dot(p),z.dot(p)}+t-p*(k.dot(p)+d);
        float weights[15]={.5f*(x.x-y.y),.5f*(mean-z.z),
            .5f*(x.y+y.x),.5f*(x.z+z.x),.5f*(y.z+z.y),-k.x,-k.y,-k.z,
            t.x,t.y,t.z,.5f*(z.y-y.z),.5f*(x.z-z.x),.5f*(y.x-x.y),scale};
        V basis[18]{};
        projective::fields(p,12,basis);
        assert(projective::count(12)==15);
        V actual{};
        for(int i=0;i<15;++i)actual=actual+basis[i]*weights[i];
        worst=std::max(worst,(expected-actual).norm());
        assert(worst<1.e-5f);
        for(int m=8;m<16;++m){
            int n=projective::count(m);
            assert(n>=8&&n<=18);
            projective::fields(p,m,basis);
            for(int j=0;j<n;++j)assert(std::isfinite(basis[j].norm2()));
        }
    }
    printf("Infinitesimal projectivity decomposition, maximum residual %.6g\n",worst);
}
