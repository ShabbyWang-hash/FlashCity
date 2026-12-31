#include "sphere_fit.hpp"
#include <cassert>
#include <random>
using namespace sphere_fit;
static void close_(float a,float b,float e=2.e-5){
    assert(std::isfinite(a)&&fabsf(a-b)<e);
}
void verify(Sum a,Sum b,float e){
    close_((a.p-b.p).norm(),0,e);
    close_((a.n-b.n).norm(),0,e);
    close_(a.m,b.m,e);close_(a.np,b.np,e);close_(a.pp,b.pp,e);
}
int main(){
    sphere_fit::Options o{1,.7f,.04f,1,.3f,.3f,.3f,2};
    std::mt19937 gen(79);
    std::uniform_real_distribution<float> u(-1.,1.);
    auto random=[&](){return V{u(gen),u(gen),u(gen)};};
    for(int tr=0;tr<100;++tr){
        Sum x{},y{},m{};
        V shift=random();float scale=.5f+.1f*u(gen);
        for(int i=0;i<90;++i){
            V p=random(),n=random().unit();float a=.01f+.009f*u(gen);
            x.record(p,n,a);
            y.record(p*scale+shift,n,.38f*a);
        }
        m.merge(x,shift,scale,.38f);verify(m,y,2.e-6f);
        V n=random().unit(),b=random().cross(n).unit(),d=b.cross(n);
        float h=u(gen);
        Sum plane{};
        for(int i=0;i<32;++i)plane.record(b*u(gen)+d*u(gen)+n*h,n,.1f);
        Field z=estimate(plane,3.f,o);
        close_(z.distance,-3*h);
        close_(z.normal.dot(n),1.f);
    }
    for(float sign:{-1.f,1.f}){
        Sum ball{};
        for(int i=0;i<400;++i){
            V n=V{u(gen)*.6f,u(gen)*.6f,1.f}.unit();
            ball.record(n*4.f-V{0,0,4},n*sign,.01f);
        }
        auto a=estimate(ball,1,o);
        assert(a.weight>.2f);close_(a.distance,0,.002f);
        close_(a.normal.z,sign,.001f);
    }
    Sum buf[8]{};
    Bins g{2,2,2,buf};V p{.42f,.55f,.33f},test{.28f,.44f,.85f};
    for(int j=0;j<8;++j){
        V origin{float(j&1),float((j>>1)&1),float(j>>2)};
        buf[j].record(p-origin,{1,0,0},1);
    }
    auto q=g.query(test);
    Sum expected{};expected.record(p-test,{1,0,0},1.f);verify(q,expected,1.e-6f);
    Field a{.41f,.5f,{1,0,0}},b{.3f,.3f,{-1,0,0}};
    close_(combine({},b,o).distance,.3f);
    close_(combine(a,b,o).distance,.41f);
    assert(estimate(Sum{},4,o).weight==0.f);
}
