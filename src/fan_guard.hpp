#pragma once
#include "core.hpp"
// Collapse a connected, induced patch only when its boundary remains a
// simple polygon after ANY subset of the neighboring groups is contracted.
namespace ringcheck {
// In a closed star, a discarded face touches the cluster either twice
// or three times. Hence D = 2*E_internal - 2*F_internal. A connected
// proper disk has D == 2*(V-1). A whole closed sphere fails this test.
HD bool disk(int members,int discarded,int external){
    return members>1 && discarded==2*(members-1) && external>=3 && external<=32;
}
// On a valid oriented triangle mesh the original ring below must be a
// single cycle. After projecting its nodes to the neighboring groups,
// each group must occur in just one interval and at least three groups
// must remain. Restoring any neighbor only subdivides that interval.
inline bool reference_cycle(int n,const int* from,const int* to,const int* key){
    if(n<3||n>32)return false;
    unsigned used=0;
    int steps=0,i=0,exits[32];
    for(int k=0;k<n;++k){
        if(used&(1u<<i))return false;
        used|=1u<<i;
        int j=-1;
        for(int l=0;l<n;++l)if(from[l]==to[i]){
            if(j!=-1)return false;
            j=l;
        }
        if(j<0)return false;
        if(key[i]!=key[j]){
            for(int l=0;l<steps;++l)if(exits[l]==key[i])return false;
            exits[steps++]=key[i];
        }
        i=j;
    }
    return i==0 && steps>=3;
}
// Require both projected area and a normal cone. Positive area in
// the old face's tangent plane alone can still fold a steep height field.
// cos^2 >= .925 keeps every old graph direction with |cos| > .274.
// Test every subset because neighbors can independently be vetoed.
struct Proposals {
    V a,b,c,A,B,C;
    int x,y,z;
};
HD bool compatible(V n,V a,V b,V c,float keep){
    V m=(b-a).cross(c-a);
    float d=m.dot(n),l=n.norm2();
    return d>keep*l && d*d>=.925f*l*m.norm2();
}
HD unsigned veto(const Proposals& v,unsigned active,float keep){
    V n=(v.b-v.a).cross(v.c-v.a);
    unsigned bad=0;
    // If two corners belong to a single active group, merging it drops the
    // face. Only motions of the opposite corner survive as obligations.
    if(v.x==v.y)active&=4;
    if(v.y==v.z)active&=1;
    if(v.z==v.x)active&=2;
    if((active&1)&&!compatible(n,v.A,v.b,v.c,keep))bad|=1;
    if((active&2)&&!compatible(n,v.a,v.B,v.c,keep))bad|=2;
    if((active&4)&&!compatible(n,v.a,v.b,v.C,keep))bad|=4;
    float da=(v.A-v.a).norm2(),db=(v.B-v.b).norm2(),dc=(v.C-v.c).norm2();
    // In each incompatible subset veto at least one proposed displacement.
    if((active&3)==3&&!compatible(n,v.A,v.B,v.c,keep))bad|=da>=db?1:2;
    if((active&6)==6&&!compatible(n,v.a,v.B,v.C,keep))bad|=db>=dc?2:4;
    if((active&5)==5&&!compatible(n,v.A,v.b,v.C,keep))bad|=dc>=da?4:1;
    if(active==7&&!compatible(n,v.A,v.B,v.C,keep))bad|=da>=db&&da>=dc?1:(db>=dc?2:4);
    return bad;
}
}
