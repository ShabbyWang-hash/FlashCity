#include "refit.hpp"
#include <cassert>
#include <random>
int main(){
    std::mt19937 g(825);
    std::normal_distribution<float> r;
    for(int i=0;i<5000;++i){
        refit::Correction h;
        V p{r(g)*.05f,r(g)*.05f,2.f+.1f*r(g)};
        V delta{.00075f*r(g),.00075f*r(g),.00075f*r(g)};
        for(float t:{-.55f,.7f,-.21f,.14f}){
            Camera c{{1,0,0},{0,1,0},{0,0,1},{t,0,0},{-t,0,0},1200,1100,800,600};
            Film f{};f.x[0]=.6f*r(g);f.y[0]=.45f*r(g);
            V target=c.project(p+delta)+V{f.x[0],f.y[0],0};
            h.observe(c,p,target,f,1600,1200,1,32,1);
            if(h.observations==1)assert(h.delta(.000001f).norm2()==0);
        }
        assert((h.delta(.000001f)-delta).norm()<1.3e-5f);
    }
}
