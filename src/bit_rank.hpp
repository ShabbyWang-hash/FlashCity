#pragma once
#include "core.hpp"
// Two words per 32 sites, a bitmap and an exclusive count in the brick.
// The local order is identical to a dense prefix scan of validity bits.
namespace compressed {
HD int count(unsigned x){
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}
HD int slot(int i){return (i>>5)*2;}
HD unsigned bit(int i){return 1u<<(i&31);}
HD int local(const int* pairs,int i){
    int j=slot(i);
    unsigned mask=unsigned(pairs[j]),at=bit(i);
    return (mask&at)?pairs[j+1]+count(mask&(at-1u)):-1;
}
// High-density fields can exceed 2^27 sites. Keep a full 32 bit id in
// those tiles and recover the 3^3 displacement from the two brick keys.
// The halo guarantees there is no wrap across a row or a slab.
HD unsigned displacement(int difference,int nx,int ny){
    int z=(difference>nx+1)-(difference< -nx-1);
    difference-=z*nx*ny;
    int y=(difference>1)-(difference< -1);
    int x=difference-y*nx;
    return unsigned(13+x+3*y+9*z);
}
}
