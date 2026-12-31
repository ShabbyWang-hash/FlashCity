#include "view_design.hpp"
#include <random>
#include <cassert>
#include <cstdio>
using namespace view_design;
int main(){
    Camera c{};c.rx={1,0,0};c.ry={0,1,0};c.rz={0,0,1};
    std::mt19937 gen(2712236);
    std::normal_distribution<float> sample;
    auto dir=[&](){return V{sample(gen),sample(gen),sample(gen)}.unit();};
    double worst=0;
    for(int trial=0;trial<2500;++trial){
        float angle=std::abs(sample(gen));
        float a=cosf(angle),b=sinf(angle);
        Camera other=c;other.rx={a,b,0};other.ry={-b,a,0};
        V center=V{sample(gen),sample(gen),-1.f}.unit();
        Resolution A,B;
        for(int i=0;i<64;++i){
            auto v=dir();float p=.25f;float mass=.55f;
            Direction f=tangent(c,center,v,p,mass),g=tangent(other,center,v,p,mass);
            float gain=A.ratio(f),prev=A.determinant();
            auto h=dir();Direction pending=tangent(c,center,h,p,.6f);
            float before=A.ratio(pending);
            A.add(f);B.add(g);
            float after=A.ratio(pending);
            assert(after<before+1.e-4f);
            float diff=std::abs(A.determinant()-gain*prev)/A.determinant();
            assert(diff<1.e-5);
            worst=std::max(worst,double(std::abs(A.determinant()-B.determinant())/A.determinant()));
            assert(worst<1.e-4);
        }
    }
    Resolution q;
    q.add({1,0});
    assert(q.ratio({1,0})<q.ratio({0,1}));
    Choice best{0,2};
    best.consider(0,1);best.consider(0,3);assert(best.j==1);
    for(int stride:{16,32,64})for(int w:{23,87,1633})for(int h:{13,92,593}){
        int k=0;
        for(int i=0;i<3;++i)for(int y=0;y<h;y+=stride)for(int x=0;x<w;x+=stride){
            assert(k==tile_id(i,w,h,stride,x,y));
            assert(k==tile_id(i,w,h,stride,std::min(w-1,x+stride-1),std::min(h-1,y+stride-1)));
            ++k;
        }
    }
    printf("160000 marginal gains and camera-frame rotations, maximum relative error %.7g\n",worst);
}
