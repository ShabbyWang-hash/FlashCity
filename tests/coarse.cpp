#include "scene.cpp"
#include <cassert>
#include <random>
int main(){
    using namespace tracks_lsq;
    const int c=3;
    std::mt19937 gen(227);
    std::normal_distribution<double> dist;
    auto random=[&](){
        X x(c);
        for(auto& a:x)for(auto& p:a.a)p=dist(gen);
        return x;
    };
    vector<System> pre(c);
    vector<Coupling> cross;
    Vec w{};for(double& a:w.a)a=1.;
    for(auto& p:pre)p.chol(w);
    vector<X> modes;
    for(int i=0;i<10;++i)modes.push_back(random());
    vector<X> basis;
    for(int i=0;i<20;++i)basis.push_back(random());
    auto A=[&](const X& a,X& b){
        b=a;
        for(auto& v:basis){
            double k=Fit::dot(a,v);
            for(int i=0;i<c;++i)b[i].add(k,v[i]);
        }
    };
    modes.push_back(modes[1]);modes.push_back(X(c));
    CoarseSolve g;g.build(modes,A);
    assert(g.z.size()==10);
    for(int t=0;t<80;++t){
        X r=random(),p=random(),q(c),a(c),b(c),tmp;
        g.apply(pre,cross,p,a,tmp);
        g.apply(pre,cross,r,b,tmp);
        assert(Fit::dot(a,p)>0.);
        assert(std::abs(Fit::dot(p,b)-Fit::dot(r,a))<1.e-9);
        X sol(c);
        g.initial(sol,r);
        for(auto& v:g.z)assert(std::abs(Fit::dot(v,r))<1.e-9);
        g.apply(pre,cross,r,a,tmp);
        for(auto& v:g.az)assert(std::abs(Fit::dot(v,a))<1.e-9);
    }
    for(int j=0;j<int(g.z.size());++j){
        X tmp,check(c);
        g.apply(pre,cross,g.az[j],check,tmp);
        for(int i=0;i<c;++i){
            check[i].add(-1.,g.z[j][i]);
            assert(check[i].dot(check[i])<1.e-15);
        }
    }
}
