#include "order.hpp"
#include <cassert>
#include <random>
#include <iostream>
int main(){
    MomentOptions o;
    std::mt19937 r(710443);
    std::uniform_real_distribution<float> x(-1,1);
    std::uniform_real_distribution<float> u(.025f,1);
    int active=0,pairs=0;
    double cost0=0,cost1=0;
    for(int i=0;i<32000;++i){
        auto random=[&]{return V{x(r),x(r),x(r)}.unit();};
        V n=random();
        o.order_cos=.85f*x(r);o.order_floor=u(r);o.order_axis=.58f*u(r);o.order_pin=.01f+u(r);
        float mass=u(r),shift=x(r)*.85f;
        ordering::Edge edges[6];
        float s[6];
        ordering::Step h{};
        for(int j=0;j<6;++j){
            int axis=j/2;float sign=(j&1)?1:-1;
            float v=sign*(axis==0?n.x:axis==1?n.y:n.z);
            auto plane=ordering::edge(n,n,axis,sign,o);
            assert(!plane.energy(v)&&!plane.correction(v));
            auto opposed=ordering::edge(n,n*(-1.f),axis,sign,o);
            assert(!opposed.w);
            auto m=random();
            auto e=ordering::edge(n,m,axis,sign,o);
            auto inv=ordering::edge(m,n,axis,-sign,o);
            float t=x(r)*2.f;
            assert(e.energy(t)==inv.energy(-t));
            assert(e.correction(t)==-inv.correction(-t));
            s[j]=t;edges[j]=e;
            h.add(e,t);
            active+=e.energy(t)>0;
            ++pairs;
        }
        auto cost=[&](float q){
            float value=.5f*o.order_pin*(.22f+.78f*mass)*q*q;
            for(int j=0;j<6;++j)value+=edges[j].energy(s[j]-(q-shift));
            return value;
        };
        float v=h.solve(shift,mass,o);
        assert(fabsf(v)<=o.order_limit);
        assert(cost(v)<=cost(shift)+1e-5f);
        cost0+=cost(shift);cost1+=cost(v);
    }
    assert(active>2000 && cost1<.85*cost0);
    // A 1-D folded sheet has three roots despite a constant outward normal.
    // A second surface with the opposing normal is unaffected by that hinge.
    o=MomentOptions{};o.order_limit=1.1f;
    float init[]={-1.4f,-.6f,.27f,-.24f,.45f,1.21f},d[6];
    std::copy(init,init+6,d);
    V n{1.f,0,0};
    for(int i=0;i<8;++i)for(int b=0;b<2;++b)for(int j=b;j<6;j+=2){
        ordering::Step h{};
        if(j>0)h.add(ordering::edge(n,n,0,-1,o),d[j-1]-d[j]);
        if(j<5)h.add(ordering::edge(n,n,0,1,o),d[j+1]-d[j]);
        d[j]=init[j]+.01f*nearbyintf(100.f*h.solve(d[j]-init[j],1.f,o));
    }
    int roots=0;
    for(int j=1;j<6;++j)roots+=(d[j]>0)!=(d[j-1]>0);
    assert(roots==1);
    std::cout<<pairs<<" order checks, "<<active<<" violated, energy ratio "<<cost1/cost0<<", 3 -> "<<roots<<" roots\n";
}
