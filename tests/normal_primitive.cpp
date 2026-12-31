#include "normal_primitive.hpp"
#include <random>
#include <cassert>
#include <cstdio>
using namespace normal_primitive;
static float eval(float z,float tangent2,float mix,float core){
    return z*weight(z*z+tangent2,z*z,mix,core);
}
static int roots(float d,float mix){
    int prev=0,count=0;
    for(int i=-8192;i<=8192;++i){
        float z=i*(1.f/8192);
        float f=eval(z+d,0,mix,.45f)+eval(z-d,0,mix,.45f);
        int s=int(f>0)-int(f<0);
        if(!s)continue;
        if(prev&&prev!=s)++count;
        prev=s;
    }
    return count;
}
int main(){
    std::mt19937 g(80713);
    std::uniform_real_distribution<float> uniform(0,1);
    double worst=0,slope=0;
    for(int i=0;i<100000;++i){
        float t=.7f*uniform(g),z=std::sqrt(.77f-t)*(2*uniform(g)-1);
        double a=1.-t,step=z/64.,area=0;
        for(int j=0;j<=64;++j){
            double x=j*step;
            area+=((j==0||j==64)?1:j&1?4:2)*(a-x*x)*(a-x*x);
        }
        double f=eval(z,t,1,.8f);
        worst=std::max(worst,std::abs(f-area*step/3.));
        constexpr float h=.001f;
        double derivative=(eval(z+h,t,1,.8f)-eval(z-h,t,1,.8f))/(2.*h);
        slope=std::max(slope,std::abs(derivative-std::pow(a-double(z)*z,2)));
        assert(weight(1.f,z*z,1,.8f)==0.f);
    }
    assert(worst<3.e-7&&slope<2.e-4);
    assert(roots(.47f,0)==3&&roots(.47f,1)==1);
    assert(roots(.51f,0)==3&&roots(.51f,1)==5);
    std::printf("100000 interior queries, quadrature %.3g, slope %.3g. Roots 0.94R 3->1, 1.02R 3->5\n",worst,slope);
}
