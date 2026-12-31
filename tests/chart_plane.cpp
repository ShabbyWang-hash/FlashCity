#include "chart_plane.hpp"
#include <random>
#include <cassert>
static V rotate(V p,V r,float t){
    return p*std::cos(t)+r.cross(p)*std::sin(t)+r*(r.dot(p)*(1-std::cos(t)));
}
int main(){
    Camera c{{1,0,0},{0,1,0},{0,0,1},{},{},1012,924,770,615};
    std::mt19937 gen(375);
    std::uniform_real_distribution<float> u(-1,1);
    for(int i=0;i<25000;++i){
        float span=32+24*u(gen),x=780+650*u(gen),y=600+440*u(gen);
        float dx=u(gen)*.96f,dy=u(gen)*.96f;
        float ia=std::exp(6.f*u(gen)),ib=ia*(1+.012f*u(gen));
        if(dx*dx+dy*dy<.09f)continue;
        V a=c.ray(x,y),b=c.ray(x+dx*span,y+dy*span);
        V n=chart_plane::facing(a,b,ia,ib);
        V s=chart_plane::slope(c,span,a,b,ia,ib,true);
        V d=a*ib-b*ia;
        V tangent=n.cross(a.unit()+b.unit());
        assert(std::abs(n.dot(d.unit()))<.0001f);
        assert(std::abs(tangent.dot(d.unit()))<.0001f);
        assert((n-chart_plane::facing(b,a,ib,ia)).norm()<.0001f);
        if(a.dot(n)>.081f*a.norm()){
            float value=s.dot({1,dx,dy});
            assert(std::abs(value/ib-1)<.0001f);
        }
        V r=V{u(gen),u(gen),u(gen)}.unit();float t=3*u(gen);
        V m=chart_plane::facing(rotate(a,r,t),rotate(b,r,t),ia*.032f,ib*.032f);
        assert((m-rotate(n,r,t)).norm()<.001f);
        V p=chart_plane::facing(a,a,ia,ia);
        assert((p-a.unit()).norm()<.00001f);
    }
}
