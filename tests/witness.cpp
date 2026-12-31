#include "witness.hpp"
#include <cassert>
int main(){
    MomentOptions o;
    o.strength=.15f;
    V n{0,0,1},eye{.02f,.12f,.93f};
    auto a=witness::infer(eye,n,4,3,.8,.63,2,0,o);
    auto b=witness::infer(eye,n,4,3,.8,.63,2,10,o);
    auto z=witness::infer(eye,n,1,7,.8,.63,2,0,o);
    auto t=witness::infer(n,n,3,7,.8,.63,2,0,o);
    auto f=witness::infer(eye,n,4,3,0,.63,2,0,o);
    assert(a.floor>0&&a.floor>b.floor&&z.floor==0&&t.floor==0);
    assert(a.floor>f.floor&&f.tilt==0&&f.anchor==0);
    assert(witness::bucket(17)==witness::bucket(49));
    unsigned votes=0;
    for(int i=0;i<32;i++)votes|=witness::bucket(i);
    assert(votes==0xffffffffu);
    printf("Mixed cell %.4f / contradiction %.4f / flat %.4f\n",a.floor,b.floor,f.floor);
}
