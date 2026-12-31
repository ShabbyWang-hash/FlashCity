#include "normal_primitive.hpp"
#include <cassert>
#include <random>
#include <cstdio>
using namespace normal_primitive;

double profile(double u,double decay){
    return (u>=1?0:u*(1-u)*(1-decay*u));
}
static int count(double D,double a,double b,float k){
    int last=0,r=0;
    for(int j=0;j<=2000;++j){
        double u=std::max(0.,D-1.)+j*(std::min(1.,D)-std::max(0.,D-1.))/2000.;
        double f=a*profile(u,k)-b*profile(D-u,k);
        if(f==0)continue;
        int s=f>0?1:-1;
        if(last&&s!=last)++r;
        last=s;
    }
    return r;
}
int main(){
    std::mt19937 g(571702);
    std::uniform_real_distribution<float> u(0,1);
    double worst=0;
    for(int j=0;j<20000;++j){
        double a=.001+u(g),b=.001+u(g);
        float t=u(g)*.99f;
        double x=u(g),l=std::sqrt(1.-t),z=l*x;
        double ref=std::pow(l,5)*profile(x,.08);
        worst=std::max(worst,std::abs(ref-z*chord(t+z*z,z*z,.08f,1.f)));
        double close=.01+.9599*u(g),far=1.0001+.99*u(g);
        assert(count(close,a,b,.08f)==1);
        assert(count(far,a,b,.08f)==1);
        assert(count(.01+.98999*u(g),a,b,0.f)==1);
    }
    assert(worst<5.e-7);
    assert(count(.94,1,1,.08f)==1);
    assert(count(.999,1,1,.08f)==3);
    assert(count(1.02,1,1,.08f)==1);
    printf("60000 overlapping chord pairs, one interior crossing, max profile error %.3g\n",worst);
}
