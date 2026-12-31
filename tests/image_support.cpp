#include "image_support.hpp"
#include <cassert>
int main(){
    using image_support::Footprint;
    Footprint a,b,c;
    for(int x=-25;x<=25;++x)for(int y=-25;y<=25;++y){
        a.add(.04*x,.04*y,.5);
        b.add(.004*x-.57,.004*y+.27,.5);
        c.add(.004*x,.004*y,.5);
    }
    assert(a.extent()>1290&&b.extent()<14);
    assert(std::abs(c.extent()-b.extent())<1.e-9);
    assert(a.multiplier(20)<b.multiplier(20));
    assert(Footprint{}.multiplier(0)==1);
    assert(Footprint{}.multiplier(10)==401);
}
