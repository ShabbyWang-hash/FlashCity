#include "area_bound.hpp"
#include <random>
using namespace chords;
int main(){
    std::mt19937 gen(1810);
    std::uniform_real_distribution<float> u(-1.f,1.f);
    auto rnd=[&](){return V{u(gen),u(gen),u(gen)};};
    int count=0,clamped=0;
    float smallest=1.f;
    for(int t=0;t<250000;++t){
        V a=rnd(),b=rnd(),c=rnd();
        V n=(b-a).cross(c-a);
        if(n.norm2()<.0001f)continue;
        V da=rnd(),db=rnd(),dc=rnd();
        int power=limit_motion(a,b,c,a+da,b+db,c+dc,.10f,true);
        ++count;if(power)++clamped;
        float h=amount(power);
        for(int i=0;i<20;++i){
            float e=area_relative(n,a+da*(h*fabsf(u(gen))),b+db*(h*fabsf(u(gen))),c+dc*(h*fabsf(u(gen))));
            smallest=fminf(smallest,e/n.norm2());
            if(e<.0998f*n.norm2())return 1;
        }
    }
    printf("Randomized box test, %d triangles with %d reductions, min fraction %.7g\n",count,clamped,smallest);
    return count<240000||clamped<100000;
}
