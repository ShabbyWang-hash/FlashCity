#include "plane_ties.hpp"
#include <cassert>
#include <random>
using namespace plane_ties;
struct Point {
    Mat cov;
    V apply(V x)const{return cov.apply(x);}
};
int main(){
    std::mt19937 rng(1305);
    std::uniform_real_distribution<float> u(-1.f,1.f);
    auto r=[&](){return u(rng);};
    vector<Sample> pts;
    for(int i=0;i<1200;++i){
        V p{r(),r(),r()};
        if(i<650)p.z=.1f*p.x-.21f*p.y+.006f*r();
        if(i>=650&&i<1050)p.x=.25f*p.z+.46f+.007f*r();
        pts.push_back({p,i,1.f});
    }
    Finder finder{{},500,.01,.1,.85,.7,4,0};
    auto groups=finder.solve(pts);
    assert(groups.size()==2);
    assert(std::abs(groups[0].n.dot(V{-.1f,.21f,1}.unit()))>.9999f);
    assert(std::abs(groups[1].n.dot(V{1,0,-.25f}.unit()))>.9999f);
    vector<Point> inv(pts.size());vector<V> x(pts.size()),y(x);
    for(size_t i=0;i<x.size();++i){
        x[i]={r(),r(),r()};y[i]={r(),r(),r()};
        Mat m{};m.pin(.5f);m.add({r(),r(),r()},2.f);inv[i]={m};
    }
    for(auto& g:groups){
        g.factor(inv);
        V h=g.plane(x,true),a=g.plane(x,false),b=g.plane(y,false);
        double reduced=0,full=0,xx=0,xy=0,yx=0;
        V force{};
        for(auto& l:g.links){
            int j=l.track;
            float rx=x[j].dot(g.n),ry=y[j].dot(g.n);
            float gap=rx+l.target-h.dot(l.phi);
            float f=l.weight*gap;
            V dz=l.lift*(-f);
            // Evaluate the unreduced energy with the recovered optimal point offsets.
            full+=dz.dot(inv[j].cov.inverse().apply(dz))+l.base*sq(gap+dz.dot(g.n));
            reduced+=l.weight*sq(gap);
            force=force+l.phi*f;
            xx+=rx*l.weight*(rx-a.dot(l.phi));
            xy+=ry*l.weight*(rx-a.dot(l.phi));yx+=rx*l.weight*(ry-b.dot(l.phi));
        }
        assert(std::abs(full-reduced)<1.e-5*full&&force.norm()<.0005);
        assert(xx>=0&&fabs(xy-yx)<1.e-4);
        printf("%zu landmarks | explicit %.9g marginalized %.9g | symmetry error %.2g\n",
               g.links.size(),full,reduced,std::abs(xy-yx));
    }
}
