#include "returns.hpp"
#include <cassert>
int main(){
    using namespace returns;
    double s=0,u=0;
    const int n=100000;
    for(int i=0;i<n;++i){
        float x=(i+.5f)*4.f/n-2.f;
        s+=kernel(x);u+=kernel(x)*(1+x*.31f);
    }
    assert(std::abs(s/n)<1e-7&&std::abs(u/n)<1e-7);
    MomentOptions o;
    Peak p{};
    assert(p.signal(0,.4f,.9f,o)==0);
    p.observe(.01f,1.f,.98f);
    assert(p.signal(0,.4f,.9f,o)==0);
    for(int i=1;i<5;++i)p.observe(.01f,1.f,.98f);
    assert(p.signal(0,.4f,.9f,o)>.99f);
    assert(p.signal(0,0.f,.9f,o)==0);
    assert(p.signal(128,.4f,.9f,o)==0);
    for(int i=0;i<11;++i)p.observe(-.6f,1.f,.98f);
    assert(p.signal(0,.4f,.9f,o)==0);
    printf("moment leakage %.9g, %.9g\n",s/n,u/n);
}
