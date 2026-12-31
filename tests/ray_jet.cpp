#include "ray_jet.hpp"
#include <cassert>
#include <random>
using namespace rayjet;
int main(){
    MomentOptions o;
    std::mt19937 gen(719);
    std::uniform_real_distribution<float> u(-1,1);
    auto sample=[&]{return u(gen);};
    double worst=0;
    for(int k=0;k<16000;++k){
        V n=V{sample(),sample(),sample()}.unit();
        Chart b=Chart::make(n);
        assert(fabsf(b.x.dot(n))<1.e-6f&&fabsf(b.y.dot(n))<1.e-6f&&fabsf(b.x.dot(b.y))<1.e-6f);
        float a=sample()*.30f,d=sample()*.30f,h=sample()*.22f;
        V actual=n-(b.x*a+b.y*d);
        Fit fit;
        for(int j=0;j<24;j++){
            V look=(n+b.x*(.8f*sample())+b.y*(.8f*sample()))*64.f;
            V target=b.x*sample()+b.y*sample();
            V ray=(target-look).unit();
            float depth=(h-actual.dot(look))/actual.dot(ray);
            fit.tap(b,n,ray,look,1.f,depth,1.f,o);
        }
        auto r=fit.solve(0.f,.1f);
        assert(r.confidence>0);
        float err=fabsf(r.dx-a)+fabsf(r.dy-d)+fabsf(r.d-h);
        worst=std::max(worst,double(err));
    }
    assert(worst<.0001);
    Fit line;
    for(int i=0;i<5;++i)line.add(i,2*i,i,2*i,.3f,1);
    assert(line.solve(.2f,.1f).confidence==0);
    // Duplicating the same tangent sample with opposite radial errors
    // cancels the noise exactly when the instrument is exogenous.
    Fit adjusted,baseline;
    for(int i=0;i<1024;++i){
        float x=sample(),y=sample(),z=.16f*x-.08f*y+.1f;
        for(float e:{.31f,-.31f}){
            float u=x+e*.74f,v=y-e*.12f;
            adjusted.add(x,y,u,v,z+e,.5f);
            baseline.add(u,v,u,v,z+e,.5f);
        }
    }
    auto a=adjusted.solve(0,.1f),b=baseline.solve(0,.1f);
    assert(fabsf(a.dx-.16f)<.0001f&&fabsf(a.dy+.08f)<.0001f&&fabsf(a.d-.10f)<.0001f);
    assert(fabsf(b.dx-.16f)>.05f);
    std::printf("16000 plane fits, max error %.6g. True tilt .16, sample %.5f, instrument %.5f\n",worst,b.dx,a.dx);
}
