#include "layers.hpp"
#include <cassert>
#include <random>

int main(){
    std::mt19937 rng(4521);
    auto draw=[&](){return float(std::uniform_real_distribution<>(0,1)(rng));};
    MomentOptions o;
    for(int i=0;i<50000;++i){
        float h=draw()*4,c=draw()*3,r=layers::fraction(h,c,.21f);
        assert(r>=0&&r<=1&&layers::fraction(h+.002f,c,.21f)>=r);
        assert(layers::fraction(h,c+.03f,.21f)<=r);
        float views=draw()*8,spread=draw()*.8f,hits=draw()*2.45f;
        auto q=layers::inspect(r,views,spread,hits,draw(),draw(),o);
        assert(q.penalty>=o.layer_air-1.e-6f&&q.penalty<=1);
        assert(q.blend>=0&&q.blend<=o.layer_eye);
        assert(q.weight>=1&&q.weight<=o.layer_gain);
        if(views<=1.35f)assert(q.penalty==1&&q.weight==1&&q.blend==0);
        float w=layers::diffusion(r,draw(),o);
        assert(w>=o.layer_diffuse-1.e-6f&&w<=1);
    }
    assert(layers::diffusion(0,1,o)==1);
    printf("50000 layer checks passed\n");
}
