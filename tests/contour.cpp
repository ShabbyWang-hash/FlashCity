#include "contour.hpp"
#include <cassert>
#include <random>
using namespace contour;
// Energy difference between turning on a cube and leaving it off.
int main(){
    MomentOptions o;o.cross_mass=1;
    Sample c[8],d[8];
    for(int i=0;i<8;++i)c[i]={i<4?-.3f:.7f,32};
    unsigned s=graph(c,o);
    assert(bias(s)==0);
    for(int j=0;j<6;++j)assert(length(s,j)==(j<4?10:0));
    assert(choose(s,15,false,.3f)&&!choose(s,0,true,.3f));
    std::mt19937 rd(8198738);
    double change=0;int matches=0;
    for(int t=0;t<60000;++t){
        auto sample=[&](){return Sample{(int(rd()%100)-50)*.0123f,1+int(rd()%120)};};
        for(int i=0;i<8;++i)c[i]=sample();
        unsigned x=graph(c,o);
        for(int axis=0;axis<3;++axis){
            for(int j=0;j<8;++j)d[j]=((j>>axis)&1)?sample():c[j|(1<<axis)];
            unsigned y=graph(d,o);
            if(length(x,axis*2+1))++matches;
            assert(length(x,axis*2+1)==length(y,axis*2));
        }
        if(!x)continue;
        for(unsigned mask=0;mask<64;++mask){
            bool old=t&1;
            float lambda=.125f*float(1+(t%11));
            auto energy=[&](bool active){
                float e=active?-float(bias(x)):0.f;
                for(int i=0;i<6;++i)if(active!=bool(mask>>i&1))e+=lambda*length(x,i);
                return e;
            };
            bool kept=choose(x,mask,old,lambda);
            assert(energy(kept)<=energy(!kept));
            change+=energy(kept)-energy(old);
        }
    }
    std::printf("60000 cells, %d identical shared costs, aggregate local energy change %.2f\n",matches,change);
    assert(matches>110000&&change<0);
}
