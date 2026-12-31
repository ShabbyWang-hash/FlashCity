#include "crease.hpp"
#include <random>
#include <cassert>
using namespace crease;
int main(){
    std::mt19937 rng(702);
    auto val=[&](){return std::uniform_real_distribution<float>(0.f,1.f)(rng);};
    float error=0;
    for(int i=0;i<32000;++i){
        float a=val()*2-1,b=a+.02f+val(),q=.04f+val()*.92f;
        float m=a*q+b*(1-q),x=a-m,y=b-m;
        float v=x*x*q+y*y*(1-q),t=x*x*x*q+y*y*y*(1-q);
        error=std::max(error,std::abs(m+extremum(v,t,1)-b));
        error=std::max(error,std::abs(m+extremum(v,t,-1)-a));
        MomentOptions o;
        float u=correction({{1.f,0,0},v,0,t},o);
        assert(u==0);
        float sign=val()-.5f;
        Response r{{.6f,0,.5f},v,sign,t};
        float d=correction(r,o);
        assert(d*sign>=0&&std::abs(d)<=o.crease_clip);
        assert(std::abs(d+correction({r.tangent,v,-sign,-t},o))<1.e-6f);
    }
    printf("64000 extremal roots, max error %.8f\n",error);
    assert(error<1.e-5f);
}
