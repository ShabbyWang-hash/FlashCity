#include "normal_primitive.hpp"
#include <cassert>
#include <random>
#include <cstdio>
using namespace normal_primitive;
int main(){
    std::mt19937 gen(8107);
    std::uniform_real_distribution<float> u(0,1);
    double worst=0,opp=0,same=0;
    for(int j=0;j<50000;++j){
        V n[32],t{},v{};
        double w[32],d[32];
        int m=1+gen()%32;
        double total=0,mu=0;
        float beta=u(gen);
        for(int i=0;i<m;++i){
            n[i]=V{u(gen)-.5f,u(gen)-.5f,u(gen)-.5f}.unit();
            d[i]=2*u(gen)-1;
            w[i]=u(gen)+.003;
            total+=w[i];mu+=w[i]*d[i];t=t+n[i]*w[i];v=v+n[i]*(w[i]*d[i]);
        }
        V h=t.unit();
        double sw=0,sd=0;
        for(int i=0;i<m;++i){
            double a=w[i]*(1+beta*h.dot(n[i]));
            sw+=a;sd+=a*d[i];
        }
        worst=std::max(worst,std::abs(sd/sw-sided(mu/total,t*(1./total),v*(1./total),beta)));
        float D=.35f+.65f*u(gen),x=.6f*(u(gen)-.5f);
        // Compare two parallel, oppositely oriented observations.
        double a=chord(x*x,x*x,0,1,1),b=chord((x-D)*(x-D),(x-D)*(x-D),0,1,1)*(.03f+u(gen));
        assert(a>0);
        double y=D-x,sum=a+b;
        float p=(a*x+b*y)/sum;
        V z{0,0,1};
        if(std::abs(a-b)>.01*sum){
            auto val=sided(p,z*((a-b)/sum),z*((a*x-b*y)/sum),1);
            opp=std::max(opp,std::abs((a>b?x:y)-val));
        }
        same=std::max(same,std::abs(double(p)-sided(p,z,z*p,1)));
        float t0=u(gen);
        float r=t0*chord(t0*t0,t0*t0,0,1,1);
        float rt=1-t0;
        assert(std::abs(r-rt*chord(rt*rt,rt*rt,0,1,1))<2.e-7f);
    }
    printf("50000 sets, maximum errors dense %.3g antipodal %.3g uniform %.3g\n",worst,opp,same);
    assert(worst<2.e-6&&opp<3.e-7&&same<1.e-7);
    assert(sided(.02f,V{},V{},1)==.02f);
}
