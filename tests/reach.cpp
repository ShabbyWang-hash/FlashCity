#include "reach.hpp"
#include <random>
#include <cassert>
#include <cstdio>
namespace {
using namespace reach;
constexpr int width=5,n=width*width;
struct Site {float contact,sight,survival,h;};
using Grid=std::array<Site,n>;
float height(int j){return float(j)/n-0.5f;}
// Expand all first-hit walks directly in double precision. Include losses
// to the exterior and explicit per-node stopping, crossing and time terms.
void expand(const Grid& a,int i,int k,double w,double& p,double& d){
    int x=i%width,y=i/width;
    auto v=a[i];
    double survive=v.survival*(.78+.22*v.sight);
    double finish=w*survive*v.contact;
    p+=finish;d+=v.h*finish;
    if(k==0)return;
    double next=w*survive*(1.-v.contact)*.994;
    for(int s=-1;s<=1;++s)for(int t=-1;t<=1;++t){
        if((!s&&!t)||x+s<0||x+s>=width||y+t<0||y+t>=width)continue;
        expand(a,i+s+t*width,k-1,next*((s&&t)?.05:.2),p,d);
    }
}
void solve(const Grid& a,int steps,double& worst){
    std::array<Value,n> state{},next{};
    for(int step=0;step<=steps;++step){
        for(int i=0;i<n;++i){
            int x=i%width,y=i/width;
            Value v{};
            for(int s=-1;s<=1;++s)for(int t=-1;t<=1;++t){
                if(x+s<0||x+s>=width||y+t<0||y+t>=width)continue;
                v.add(state[i+s+t*width],kernel(s,t));
            }
            auto z=a[i];Rule r(z.contact,z.sight,z.survival,.994f,.22f);
            assert(r.terminate>=0&&r.continue_to_neighbor>=0&&r.terminate+r.continue_to_neighbor<=1.000001f);
            next[i]=v.update(r,z.h,{z.h+1,2-z.h,1});
            assert(next[i].p>=state[i].p-1.e-7&&next[i].p<=1.f);
        }
        state=next;
    }
    for(int i=0;i<n;++i){
        double p=0,d=0;
        expand(a,i,steps,1,p,d);
        Value r=state[i];
        worst=std::max({worst,std::abs(r.p-p),std::abs(r.d-d),std::abs(r.color.x-d-p),
                        std::abs(r.color.y-2*p+d),std::abs(r.color.z-p)});
    }
}
}
int main(){
    std::mt19937 rng(3037);std::uniform_real_distribution<float> unit(0,1);
    double worst=0;
    for(int rep=0;rep<300;++rep){
        Grid a{};
        for(int j=0;j<n;++j)a[j]={unit(rng),unit(rng),unit(rng),height(j)};
        solve(a,4,worst);
    }
    Evidence e{};
    e.add(-5.f,.7f,.8f,1,2);assert(e.visible==0.f&&e.negative()==0.f);
    e.add(.01f,.7f,.8f,1,2);assert(e.positive()>.4f&&e.negative()==0.f);
    float prev=e.permeability(1);
    for(int k=0;k<24;++k){
        e.add(5.f,.8f,.85f,1,2);
        float r=e.permeability(1);
        assert(r<prev&&e.positive()+e.negative()<=1.f);prev=r;
    }
    assert(worst<1.e-6);
    std::printf("7500 hitting probabilities, attributes and 4-step walks, max error %.3g\n",worst);
}
