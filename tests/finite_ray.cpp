#include "finite_ray.hpp"
#include <cassert>
using namespace frustumvote;
Hit evaluate(float offset,float dist2,float inhibit,bool duplicate){
    Acc a;
    for(int k=0;k<4;++k)
        a.add(.6f,(k==0||duplicate)?offset:-6.f,dist2,.8f,1.1f,.9f,1.2f);
    return a.finish(2.4f,.48f,inhibit);
}
int main(){
    auto all=evaluate(.02f,0,1.f,true);
    assert(fabsf(all.offset-.02f)<1.e-6f && all.score>.64f && all.score<.8f);
    auto far=evaluate(.02f,10,1.f,true);
    assert(far.score<all.score*.03f);
    auto open=evaluate(-6,0,5,false),covered=evaluate(6,0,5,true);
    assert(open.score==0&&open.free>.79f&&covered.near>.79f&&covered.free==0.f);
    auto x=evaluate(0.f,0,.0f,false),y=evaluate(0.f,0,5.f,false);
    assert(x.free>y.free&&x.score==y.score&&y.score>0);
    auto s=evaluate(-.42f,.3f,1,true),t=evaluate(.42f,.3f,1,true);
    assert(fabsf(s.offset+t.offset)<1.e-7f&&s.score==t.score);
    printf("four rays -> score %.4f, partial %.4f, free %.4f -> %.4f\n",all.score,y.score,x.free,y.free);
}
