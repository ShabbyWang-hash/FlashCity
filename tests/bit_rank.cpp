#include "bit_rank.hpp"
#include <cassert>
#include <random>
int main(){
    std::mt19937 rng(7301);
    int n=0;
    for(int k=0;k<5000;k++){
        int data[32];int total=0;
        for(int j=0;j<16;j++){
            unsigned m=rng();
            if(k%13==0)m=0xffffffff;
            if(k%11==0)m=0;
            data[j*2]=int(m);
            data[j*2+1]=total;
            for(int u=0;u<32;u++){
                int p=(m&(1u<<u))?total++:-1;
                assert(p==compressed::local(data,j*32+u));n++;
            }
        }
    }
    for(int nx:{3,4,33,650,5200})for(int ny:{3,4,15,1024})
        for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++)
            assert(compressed::displacement(x+y*nx+z*nx*ny,nx,ny)==unsigned(13+x+3*y+9*z));
    printf("%d address queries and 540 tile offsets verified\n",n);
}
