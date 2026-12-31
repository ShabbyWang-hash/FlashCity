#pragma once
#include "core.hpp"
// Two adjacent taps in one row (or column) of the four-sample footprint.
// Average exactly in one coordinate, stratify the other over different
// cameras. Uniform phase reproduces the original bilinear *sums* in
// expectation, before any min-support threshold or confidence ratio.
namespace pair_vote {
struct Pair {
    int x,y;
    bool vertical;
    float w;
    HD int column(int k)const{return x+(!vertical?k:0);}
    HD int row(int k)const{return y+(vertical?k:0);}
    HD float weight(int k)const{return k?w:1.f-w;}
};
HD Pair sample(int x,int y,float dx,float dy,bool vertical,float phase){
    if(vertical)return {x+(dx>phase),y,true,dy};
    return {x,y+(dy>phase),false,dx};
}
HD float fraction(int camera,int peer,int slot){
    unsigned q=unsigned(camera)*0x7f4a7c15u+unsigned(slot)*0x9e3779b9u;
    q^=unsigned(peer)*0x1b873593u;
    return (float(q>>9)+.5f)*(1.f/8388608.f);
}
HD Pair choose(int x,int y,float dx,float dy,float mx,float my,int mode,float phase){
    bool vertical=mode==3&&fabsf(my)>fabsf(mx);
    if(mode==2)phase=.5f;
    return sample(x,y,dx,dy,vertical,phase);
}
}
