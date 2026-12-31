#include "normal_primitive.hpp"
#include <random>
#include <cstdio>
#include <cassert>
using namespace normal_primitive;
// Enumerate independent directions, then use the extremal direction to
// check equality. No use of the closed-form quadratic in the oracle.
int main(){
    std::mt19937 g(8142);
    std::uniform_real_distribution<float> u(-1,1);
    int hit=0,miss=0;float worst=0,opp=0;
    auto dir=[&](){return V{u(g),u(g),u(g)}.unit();};
    for(int i=0;i<50000;++i){
        float sum=0,mu=0,shift=u(g)*.73f;
        V n{},p{};
        int m=2+g()%29;
        for(int j=0;j<m;++j){
            float x=u(g)+shift,w=.1f+u(g)*u(g);
            w=fabsf(w)+.001f;
            V a=dir();
            sum+=w;mu+=w*x;n=n+a*w;p=p+a*(w*x);
        }
        mu/=sum;n=n*(1.f/sum);p=p*(1.f/sum);
        if(n.norm()>.85)continue;
        float endpoint=0;
        bool ok=certificate(mu,n,p,.044f,endpoint);
        assert(ok==(fabsf(mu)>p.norm()+.044f));
        if(ok){
            ++hit;
            for(int j=0;j<100;++j){
                V h=dir();
                float d=(mu+h.dot(p))/(1+h.dot(n));
                assert(d*mu>0);
                assert(fabsf(d)+2.e-5f>=fabsf(endpoint));
            }
            V h=(p-n*endpoint).unit()*(mu>0?-1.f:1.f);
            float d=(mu+h.dot(p))/(1.f+h.dot(n));
            worst=fmaxf(worst,fabsf(d-endpoint));
        }else ++miss;
        // Opposite measurements anywhere within the slab.
        V t=dir();
        float a=.2f+fabsf(u(g)),b=.2f+fabsf(u(g)),l=u(g)*.79f;
        float c=(1.f+l)*.5f,e=c*a+(1.f-c)*b;
        if(certificate(-e,t*l,t*((1-c)*b-c*a),.044f,endpoint)){
            opp=fmaxf(opp,fabsf(fminf(a,b)+endpoint));
        }
    }
    printf("Directional interval: %d certified and %d abstentions, max endpoint error %.3g, slab %.3g\n",hit,miss,worst,opp);
    assert(hit>19000&&miss>1000&&worst<4.e-6f&&opp<4.e-6f);
}
