#include "parallax_pairs.hpp"
#include <cassert>
#include <random>
#include <cstdio>
using namespace parallax_pairs;
struct Ray {V u;float w,e;};
int main(){
    std::mt19937 gen(91);std::uniform_real_distribution<float> U(-1,1);
    double worst=0;
    for(int trial=0;trial<5000;++trial){
        float w=0;
        V b{};Moments m;
        int n=2+gen()%60;
        vector<Ray> r;
        for(int i=0;i<n;++i){
            V u=V{U(gen),U(gen),1.f+.4f*U(gen)}.unit();
            float a=.55f+.44f*U(gen),e=1.2f*U(gen);
            w+=a;b=b+u*a;m.add(u,a,e);
            r.push_back({u,a,e});
        }
        double mass=0,first=0,second=0;
        for(int j=1;j<n;++j)for(int i=0;i<j;++i){
            Ray a=r[i],d=r[j];
            double t=a.w*d.w*(a.u-d.u).norm2();
            mass+=t;first+=t*.5*(a.e+d.e);
            second+=t*.5*square(a.e-d.e);
        }
        Estimate z=m.estimate(w,b);
        if(mass<1.e-3*w*w)continue;
        worst=std::max({worst,std::abs(z.mass/mass-1),std::abs(z.offset-first/mass),std::abs(z.variance-second/mass)});
        assert(worst<.0006);
    }
    Moments m;
    for(int i=0;i<64;++i)m.add(V{0,1,0},1.f,1.f);
    assert(m.estimate(64.f,{0,64,0}).mass==0.f);
    m.add({1,0,0},1,-1.f);
    auto a=m.estimate(65.f,{1,64,0});
    assert(a.mass==128.f && a.offset==0.f && a.variance==2.f);
    printf("Linear reduction vs explicit pair enumeration, max error %.6g\n",worst);
}
