#include "crossing.hpp"
#include <cassert>
#include <random>
int main(){
    using namespace rootcheck;
    MomentOptions o{};
    assert(encode(0,1,o)==0&&encode(1,1,o)==32&&encode(1,.01f,o)==0);
    assert(encode(1000,1,o)==255);
    std::mt19937 rng(4422231);int ok=0;
    for(int k=0;k<256;++k)for(int i=0;i<800;++i){
        Sample c[8];
        float m=(rng()%150+1)/32.f,h=0;
        int sum=0;
        for(int j=0;j<8;++j){
            float d=(k&(1<<j))?1.f:-1.f;
            c[j]={d*(1+int(rng()%100)),1+int(rng()%255)};
            sum+=c[j].q;
        }
        bool valid=true;
        for(int a=0;a<8;++a)for(int b=0;b<a;++b){
            if(__builtin_popcount(a^b)!=1||((k>>a)^(k>>b))%2==0)continue;
            double t=double(c[a].d)/(c[a].d-c[b].d);
            double q=c[a].q+t*(c[b].q-c[a].q);
            valid&=q+1.e-8>=m*32;
        }
        assert(valid==supported(c,m,h));ok+=valid;
        assert(supported(c,m,2.f)==(valid&&sum>=512));
        if(valid)assert(supported(c,m*.5f,h));
    }
    Sample a[]={{.05f,38},{-.95f,3}};
    assert(pair(a[0],a[1],32));
    assert(!pair({.95f,38},{-.05f,3},32));
    printf("Checked 204800 cell configurations, %d supported\n",ok);
}
