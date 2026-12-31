#include "influence.hpp"
#include "plane_ties.hpp"
#include <cassert>
#include <random>
int main(){
    using namespace plane_ties;
    std::mt19937 gen(4361);
    std::uniform_real_distribution<float> value(-1,1);
    auto vec=[&](){return V{value(gen),value(gen),value(gen)};};
    float worst=0;
    for(int k=0;k<120000;++k){
        Mat m{};m.pin(.21f);V rhs{};
        for(int j=0;j<2+k%10;++j){V a=vec();m.add(a,1);rhs=rhs+a*value(gen);}
        float x=value(gen),y=value(gen),w=.51f+.49f*value(gen);
        V a=vec(),b=vec();
        V s=m.inverse().apply(rhs);
        float u=x-s.dot(a),v=y-s.dot(b);
        m.add(a,w);m.add(b,w);rhs=rhs+(a*x+b*y)*w;
        Mat inv=m.inverse();V f=inv.apply(rhs);
        float rx=x-f.dot(a),ry=y-f.dot(b);
        auto l=influence::leave(inv,a,b,w,rx,ry,1);
        float diff=std::hypot(l.u-u,l.v-v);
        worst=std::max(worst,diff);
        assert(diff<.0002f);
        assert(influence::energy(inv,a,b,w,rx,ry,0,.8f)==rx*rx+ry*ry);
        assert(influence::energy(inv,a,b,w,rx,ry,1,0)+1.e-5f>=rx*rx+ry*ry);
    }
    printf("120000 deleted camera pairs, max error %.9g\n",worst);
}
