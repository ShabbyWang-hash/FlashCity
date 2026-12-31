#include "reproject.hpp"
#include <random>
// Independently ray/plane intersect a tilted camera with a translated
// pinhole. Test offsets over the support of a patch as well as its center.
int main(){
    std::mt19937 rng(3812);
    std::uniform_real_distribution<float> unif(-1,1);
    auto r=[&](){return unif(rng);};
    float worst=0,mean=0;int count=0;
    for(int i=0;i<20000;i++){
        float angle=.3f*r(),c=std::cos(angle),s=std::sin(angle);
        Camera a{{1,0,0},{0,1,0},{0,0,1},{},{},1100,1200,691,493};
        Camera b{{c,0,s},{0,1,0},{-s,0,c},{},{.27f*r(),.2f*r(),.25f*r()},1230,990,611,516};
        b.t=b.rotate(b.center)*(-1.f);
        V normal=V{.62f*r(),.62f*r(),1.f}.unit();
        float offset=2.f+r(),u=a.cx+r()*500.f,v=a.cy+r()*360.f;
        auto proj=[&](V p){
            V t=b.rotate(p);return V{t.x*b.fx+t.z*b.cx,t.y*b.fy+t.z*b.cy,t.z};
        };
        auto depth=[&](Camera f,float x,float y){return f.ray(x,y).dot(normal)/(offset-normal.dot(f.center));};
        float truth=depth(a,u,v);
        if(truth<=0)continue;
        V point=b.project(a.world(u,v,1.f/truth));
        float x=std::floor(point.x*.5f)*2+1,y=std::floor(point.y*.5f)*2+1;
        float k=1.f/(offset-normal.dot(b.center));
        V m=pullback(proj(a.ray(u,v)),proj(a.rx*(1.f/a.fx)),proj(a.ry*(1.f/a.fy)),proj(a.center-b.center),
                     x,y,depth(b,x,y),b.rx.dot(normal)*k/b.fx,b.ry.dot(normal)*k/b.fy);
        for(int h=-3;h<=3;++h){
            float error=std::abs(depth(a,u+h,v-2*h)-(m.x+m.y*h-2*m.z*h));
            worst=std::max(worst,error);mean+=error;++count;
        }
    }
    printf("%d independent ray checks, mean %.7g, maximum %.7g inverse-depth error\n",count,mean/count,worst);
    return worst>2.e-6f||count<130000;
}
