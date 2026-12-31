#include "fan_guard.hpp"
#include <cassert>
#include <random>
int main(){
    using namespace ringcheck;
    int F[]={1,2,3,4,5,6},T[]={2,3,4,5,6,1};
    int good[]={10,10,9,8,8,10}, bad[]={10,9,8,10,8,8},lens[]={8,8,8,9,9,8};
    int twins[]={2,3,1,5,6,4},hole[]={2,3,4,5,6,7},branched[]={2,3,4,5,6,5};
    assert(disk(3,4,6)&&!disk(3,3,6)&&!disk(3,4,2)&&!disk(4,4,6)&&!disk(3,4,33));
    assert(reference_cycle(6,F,T,good)&&!reference_cycle(6,F,T,bad)&&!reference_cycle(6,F,T,lens));
    for(auto edges:{twins,hole,branched})assert(!reference_cycle(6,F,edges,good));
    // The old normal remains in the same hemisphere, but +z reverses.
    Proposals ridge{{0,0,0},{1,0,2.8f},{0,1,0},{0,0,0},{-.03f,0,2.8f},{0,1,0},0,1,2};
    V n0=ridge.b.cross(ridge.c),n1=ridge.B.cross(ridge.c);
    assert(n0.dot(n1)>.065f*n0.norm2() && n0.z*n1.z<0);
    assert(veto(ridge,2,.065f)==2);
    std::mt19937 rng(41177);std::uniform_real_distribution<float> U(-1,1);
    auto point=[&](){return V{U(rng),U(rng),U(rng)};};
    int cases=0;
    for(int t=0;t<200000;++t){
        Proposals d{point(),point(),point(),point(),point(),point(),4,5,6};
        if(t%4==1){d.x=d.y;d.A=d.B;}
        if(t%4==2){d.z=d.y;d.C=d.B;}
        if(t%4==3){d.x=d.z;d.A=d.C;}
        unsigned active=rng()%8;
        if(d.x==d.y&&(active&3))active|=3;
        if(d.y==d.z&&(active&6))active|=6;
        if(d.z==d.x&&(active&5))active|=5;
        V n=(d.b-d.a).cross(d.c-d.a);
        unsigned forbidden=veto(d,active,.065f);
        for(unsigned s=1;s<8;++s){
            if((s&active)!=s||(s&forbidden))continue;
            if((s&3)==3&&d.x==d.y)continue;
            if((s&6)==6&&d.y==d.z)continue;
            if((s&5)==5&&d.z==d.x)continue;
            if(d.x==d.y&&((s&3)==1||(s&3)==2))continue;
            if(d.y==d.z&&((s&6)==2||(s&6)==4))continue;
            if(d.x==d.z&&((s&5)==1||(s&5)==4))continue;
            V a=s&1?d.A:d.a,b=s&2?d.B:d.b,c=s&4?d.C:d.c;
            V m=(b-a).cross(c-a);
            assert(m.dot(n)>.0649f*n.norm2()-1.e-7f);
            assert(m.dot(n)*m.dot(n)>=.92499f*n.norm2()*m.norm2()-1.e-7f);
            ++cases;
        }
    }
    printf("fan guard, %d surviving configurations\n",cases);
}
