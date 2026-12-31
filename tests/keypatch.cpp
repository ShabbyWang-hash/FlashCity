#include "keypatch.hpp"
#include <random>
#include <cassert>
using namespace keypatch;

int main(){
    constexpr int w=96,h=112;
    vector<unsigned char> rgb(3*w*h*3);
    for(int i=0;i<3;++i)for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        int a=x+4*i,b=y-2*i;
        int z=int(std::round(85+31*cos(.49*a)+24*sin(.51*b)+18*cos(.42*a-.57*b)));
        for(int k=0;k<3;++k)rgb[3*((i*h+y)*w+x)+k]=i?22+z:z;
    }
    Image img{rgb.data(),w,h};Setting cfg;cfg.passes=4;cfg.gain=1.f;
    std::mt19937 rng(76523);
    auto small=[&](){return std::uniform_real_distribution<float>(-.63f,.63f)(rng);};
    float before=0,after=0;
    int hits=0;
    for(int i=0;i<3000;++i){
        float x=22+(i*1417)%54+small(),y=24+(i*1223)%54+small();
        float dx=small(),dy=small();
        Patch p[3];
        for(int j=0;j<3;++j)
            p[j]={x-4*j+(j?0:dx),y+2*j+(j?0:dy),j,0,3,{200,0,0},{0,200,0},{0,0,1}};
        auto a=refine(img,p,0,cfg);
        hits+=a.w>.0001;
        assert(std::isfinite(a.x+a.y));
        before+=dx*dx+dy*dy;
        after+=(a.x+dx)*(a.x+dx)+(a.y+dy)*(a.y+dy);
        p[0].last=p[0].first;
        assert(refine(img,p,0,cfg).w==0);
    }
    printf("%d / 3000 supported. Position RMSE %.6f to %.6f pixels\n",hits,sqrt(before/3000),sqrt(after/3000));
    assert(hits>2900&&after<before*.03);
    Patch a{42,35,0,0,2,{130,0,0},{0,130,0},{0,0,1}},b=a;
    b.u={0,-155,0};b.v={155,0,0};
    Warp q;assert(q.set(a,b)&&fabsf(q.b+155.f/130)<1.e-5f&&q.c>1);
    b.look={0,0,-1};
    assert(!q.set(a,b));
    std::fill(rgb.begin(),rgb.end(),120);
    assert(correlate(img,a,a,cfg).w==0);
}
