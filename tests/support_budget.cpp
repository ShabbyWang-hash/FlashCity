#include "support_budget.hpp"
#include <cassert>
#include <random>
#include <cstdio>
using namespace view_design;
int main(){
    std::mt19937 g(5962);
    std::uniform_real_distribution<float> uni(-.15f,1.2f);
    double worst=0.;
    for(int i=0;i<3200;++i){
        int n=g()%13;
        float p[12];
        Chance c;
        for(int j=0;j<n;++j){
            p[j]=uni(g);float before=c.pair();
            c.add(p[j]);
            p[j]=std::clamp(p[j],0.f,1.f);
            assert(c.pair()+2e-7f>=before);
        }
        double pair=0,capped=0;
        for(int bits=0;bits<(1<<n);++bits){
            double mass=1;
            for(int j=0;j<n;++j)mass*=((bits>>j)&1)?p[j]:1.-p[j];
            int k=__builtin_popcount(unsigned(bits));
            if(k>=2)pair+=mass;
            capped+=mass*std::min(k,2);
        }
        worst=std::max({worst,std::abs(pair-c.pair()),std::abs(capped-c.capped())});
    }
    assert(worst<1.e-6);
    std::printf("support budget, 3200 exhaustive checks, max error %.3g\n",worst);
}
