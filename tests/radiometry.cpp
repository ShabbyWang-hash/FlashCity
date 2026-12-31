#include "radiometry.hpp"
#include <cassert>
#include <random>

using namespace radiometry;

// Four ideal parallel pinholes looking at z=2. At ground truth all
// differences of disparities are integers, so quantization is shared.
int main(){
    constexpr int w=160,h=140;
    constexpr float focal=200,voxel=.014f;
    Camera cams[4];
    vector<unsigned char> image(4*w*h*3),bright(image.size());
    V n{0,0,-1};
    int ids[4]={0,1,2,3};
    for(int i=0;i<4;++i){
        V eye{i==0?.50f:i==1?-.50f:0,i==2?.54f:i==3?-.54f:0,0};
        cams[i]={{1,0,0},{0,1,0},{0,0,1},eye*(-1),eye,focal,focal,w/2,h/2};
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            V p=cams[i].world(x+.5f,y+.5f,2);
            int l=std::lround(123+44*sin(63*p.x)+39*cos(68*p.y)+17*sin(30*p.x-24*p.y));
            for(int k=0;k<3;++k){
                int a=((i*h+y)*w+x)*3+k;
                image[a]=l;bright[a]=l+9*(i-2);
            }
        }
    }
    Photo a{image.data(),w,h,1},b{bright.data(),w,h,1};
    float mse=0,after=0,worst=0;
    int count=0;
    for(int i=-16;i<17;++i)for(int j=-12;j<13;++j)for(float d:{-.21f,.21f}){
        V center{.01f*(i+.15f),.01f*(j-.1f),2+voxel*d};
        V q=cams[0].camera(center),dir=n*voxel;
        float eps=.025f;
        auto t=sample(a,q,dir,cams[0],0);
        float estimate=(sample(a,q+dir*eps,dir,cams[0],0).y-sample(a,q-dir*eps,dir,cams[0],0).y)/(2*eps);
        worst=std::max(worst,std::abs(t.g-estimate));
        auto sa=shift<5>(a,cams,ids,center,n,voxel,1,0,15,.18f);
        auto sb=shift<5>(b,cams,ids,center,n,voxel,1,0,15,.18f);
        assert(std::abs(sa.distance-sb.distance)<.00011f);
        assert(sa.trust>=0&&sa.trust<=1);
        mse+=d*d;after+=(sa.distance-d)*(sa.distance-d);++count;
    }
    int lonely[4]={0,-1,-1,-1};
    assert(shift<5>(a,cams,lonely,{0,0,2},n,voxel,1,.18,15,6).trust==0);
    int empty[4]={-1,-1,-1,-1};
    assert(shift<3>(a,cams,empty,{0,0,2},n,voxel,1,1,15,6).distance==0);
    assert(sample(a,{0,0,-1},n,cams[0],0).y<0);
    printf("n=%d derivative error(max) %.6g RMSE %.6g -> %.6g vox\n",count,worst,sqrt(mse/count),sqrt(after/count));
    assert(worst<.022f&&after<.08f*mse);
}
