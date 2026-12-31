// Evaluate and refine promising parent planes in a single fine-scale pass.
// Modes 1..4 spend a fixed budget on the nearest parents. Modes 5 and 6
// add the best competing parent by its coarse score and appearance.
#include "information.cuh"
template<int taps,bool directional=false>
__global__ void lift(Level l,const Plane* previous,int pw,int ph,Plane* map,int mode,float radius,int first=0) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z+first;
    if(x>=l.w||y>=l.h)return;
    std::conditional_t<directional,Directional<taps>,Photo<false,taps>> ref;
    ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    int id=l.index(v-first,x,y);
    Plane best{1.f/l.median[v],0,0,-1};
    Plane competitor=best;
    float merit=-1.f;
    #pragma unroll 1
    for(int j=0;j<min(4,mode);++j){
        int choice=j;
        if(mode==2 && j)choice=1+((x+y+v)&1);
        int a=min(pw-1,max(0,x/2+((choice&1)?((x&1)?1:-1):0)));
        int b=min(ph-1,max(0,y/2+((choice&2)?((y&1)?1:-1):0)));
        Plane p=previous[(v*ph+b)*pw+a].shift((x-2*a-.5f)*l.step,(y-2*b-.5f)*l.step);
        if(j==0 || mode<=4)ref.offer(l,v,p,best);
        else{
            float w=p.score;
            if(mode==6){
                float y1=texel(v,(2*a+1)*l.step*l.scale,(2*b+1)*l.step*l.scale)*255.f;
                w/=1.f+.002f*(y1-ref.mean)*(y1-ref.mean);
            }
            if(w>merit){competitor=p;merit=w;}
        }
    }
    if(mode>4)ref.offer(l,v,competitor,best);
    if(radius>0)best=parabolic(l,ref,best,v,radius);
    map[id]=best;
}
