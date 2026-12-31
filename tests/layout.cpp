#include "layout.hpp"
#include <random>
using namespace layout;
int main(){
    std::mt19937 rng(8353);
    std::normal_distribution<float> normal(0.,1.);
    vector<Witness> pts;
    std::vector<std::pair<V,float>> ref={{{0,0,1},192.f},{{.48f,.64f,.60f},73.f},{{0,0,-1},-120.f}};
    for(auto q:ref){
        auto a=tangent(q.first),b=q.first.cross(a);
        for(int i=0;i<10000;++i){
            V p=a*(normal(rng)*180.f)+b*(normal(rng)*90.f)+q.first*(q.second+.33f*normal(rng));
            V n=(q.first+(a*normal(rng)+b*normal(rng))*.08f).unit();
            pts.push_back({p,1.f,n,0});
        }
    }
    for(int i=0;i<40000;++i){
        V p=V{normal(rng),normal(rng),normal(rng)}*160.f;
        V n=V{normal(rng),normal(rng),normal(rng)}.unit();
        pts.push_back({p,.88f,n,0});
    }
    MomentOptions o;o.panels=16;
    Timer start;
    auto m=layout::find(pts,o);
    std::printf("%zu planes, %d cells, %.5f s\n",m.patches.size(),m.cells,start.elapsed());
    if(m.patches.size()!=ref.size())return 1;
    for(auto q:ref){
        double err=1000;
        for(auto z:m.patches)err=std::min(err,double((q.first-z.n).norm()*100.f+std::abs(q.second-z.d)));
        std::printf("plane %.1f joint error %.6g\n",q.second,err);
        if(err>.1)return 1;
    }
    return 0;
}
