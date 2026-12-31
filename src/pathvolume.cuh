// Four edge-aware semi-global paths through a logarithmic plane-sweep
// volume (after Hirschmüller, TPAMI 2008, https://elib.dlr.de/55367/).
// A label is a physical inverse depth. Camera baselines need not be rectified.
// The path solution is only a guide to continuous slanted-plane estimation.
// The finer levels use the original unregularized photo objective.
namespace paths {
constexpr int warp=32;
struct Settings {
    int labels;
    float near,step,jitter,tilt,small,large,edge,mix_weight,bonus,width;
    __device__ float phase(int i)const {
        Random rand{mix(i+234745u)};
        return .5f+jitter*(rand.next()-.5f);
    }
    __device__ Plane at(Level l,int i,int view,int j,float position)const{
        float r=(1.f/near)*exp2f((j+position)*step);
        Random rand{mix(unsigned(i)+unsigned(j)*1294853u+17u)};
        float slope=r*tilt*(j&1)/l.cams[view].fx;
        return {r,slope*rand.noise(),slope*rand.noise(),0};
    }
};
// One pixel per thread, same source schedule and patch as M1's initial sweep.
// Lower half holds the raw score, upper half sums the four incoming messages.
template<bool experimental>
__global__ void volume(Level l,Settings q,unsigned* cost){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    Photo<experimental> ref;
    ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    float jitter=q.phase(i);
    #pragma unroll 1
    for(int k=0;k<q.labels;k++){
        float value=ref.score(l,q.at(l,i,v,k,jitter),v);
        cost[size_t(i)*q.labels+k]=__float2uint_rn(fminf(65535.f,fmaxf(0.f,value*2048.f)));
    }
}
__device__ __forceinline__ float maximum(float x){
    #pragma unroll
    for(int d=16;d>0;d/=2)x=fmaxf(x,__shfl_xor_sync(~0u,x,d));
    return x;
}
// One warp advances a complete scan line. A lane carries one label per
// group of 32, so a warp accesses consecutive words at every step.
template<int groups>
__global__ void line(Level l,Settings q,bool vertical,bool reverse,unsigned* cost){
    int line=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5),lane=threadIdx.x&31;
    int view=blockIdx.y;
    if(line>=(vertical?l.w:l.h))return;
    int length=vertical?l.h:l.w;
    float previous[groups]{},brightness=0;
    #pragma unroll 1
    for(int tick=0;tick<length;tick++){
        int t=reverse?length-1-tick:tick,x=vertical?line:t,y=vertical?t:line;
        unsigned* cell=cost+size_t(l.index(view,x,y))*(32*groups)+lane;
        float gray=texel(view,(x+.5f)*l.step*l.scale,(y+.5f)*l.step*l.scale)*255.f;
        float p2=fmaxf(q.small,q.large/(1.f+fabsf(gray-brightness)*q.edge));
        brightness=gray;
        float best=-1.e25f;
        unsigned raw[groups];
        #pragma unroll
        for(int k=0;k<groups;k++)raw[k]=cell[32*k];
        float next[groups];
        #pragma unroll
        for(int k=0;k<groups;k++){
            float a=__shfl_up_sync(~0u,previous[k],1);
            float b=__shfl_down_sync(~0u,previous[k],1);
            float left=k?__shfl_sync(~0u,previous[k-1],31):-1.e25f;
            float right=(k+1<groups)?__shfl_sync(~0u,previous[k+1],0):-1.e25f;
            float near=fmaxf(lane?a:left,lane<31?b:right)-q.small;
            float message=fmaxf(-p2,fmaxf(previous[k],near));
            cell[32*k]=raw[k]+(__float2uint_rn((message+p2)*1024.f)<<16);
            next[k]=(raw[k]&65535)*(1.f/2048.f)+message;
            best=fmaxf(best,next[k]);
        }
        best=maximum(best);
        #pragma unroll
        for(int k=0;k<groups;k++)previous[k]=next[k]-best;
    }
}
__device__ float energy(unsigned v,float blend){return (v&65535)*(1.f/2048.f)+blend*(v>>16)*(1.f/1024.f);}
__global__ void peak(Level l,Settings q,int count,const unsigned* volume,float2* guidance,Plane* map){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;
    if(i>=count)return;
    const unsigned* row=volume+size_t(i)*q.labels;
    int best=0;
    float high=-1.e25f,low=1.e25f;
    #pragma unroll 1
    for(int j=lane;j<q.labels;j+=warp){
        unsigned code=row[j];
        float val=energy(code,q.mix_weight);
        if(val>high){best=j;high=val;}
        low=fminf(low,float(code>>16));
    }
    float overall=maximum(high);
    low=-maximum(-low);
    int winner=__ffs(__ballot_sync(~0u,overall==high))-1;
    if(lane!=winner)return;
    float correction=0;
    if(best>0&&best+1<q.labels){
        float lft=energy(row[best-1],q.mix_weight),rhs=energy(row[best+1],q.mix_weight);
        correction=.5f*(rhs-lft)/fmaxf(1.e-5f,2*high-lft-rhs);
    }
    int view=i/(l.w*l.h);
    Plane p=q.at(l,i,view,best,q.phase(i)+correction);
    p.score=float(row[best]&65535)/2048.f;
    float agreement=fmaxf(0.f,(float(row[best]>>16)-low)/1024.f);
    guidance[i]={p.r,q.bonus*agreement/(1.f+agreement)};
    map[i]=p;
}
template<bool experimental>
__global__ void reevaluate(Level l,Plane* map){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    Photo<experimental> ref;
    ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    map[i].score=ref.score(l,map[i],v);
}
template<int groups>
void reduce(Level l,Settings q,int n,unsigned* cost){
    for(int d=0;d<4;d++)
        line<groups><<<dim3(ceildiv(d<2?l.h:l.w,4),n),128>>>(l,q,d>=2,d&1,cost);
}
template<bool experimental>
void solve(Level& l,Plane* map,Gpu<float2>& guidance,dim3 grid,dim3 block,const Options& o){
    int views=grid.z;
    size_t count=size_t(l.w)*l.h*views;
    require(count*o.planes<(size_t(1)<<31),"Semi-global cost volume exceeds 8 GiB");
    Settings q{o.planes,o.zmin,std::log2(o.zmin/o.zmax)/o.planes,o.path_jitter,o.path_tilt,
        o.path_slope,o.path_break,o.path_edge,o.paths,o.path_bonus,o.path_width};
    Gpu<unsigned> cost(count*o.planes);
    volume<experimental><<<grid,block>>>(l,q,cost.p);
    switch(o.planes/32){
      case 2:reduce<2>(l,q,views,cost.p);break;
      case 3:reduce<3>(l,q,views,cost.p);break;
      case 4:reduce<4>(l,q,views,cost.p);break;
      case 5:reduce<5>(l,q,views,cost.p);break;
      case 6:reduce<6>(l,q,views,cost.p);break;
      case 7:reduce<7>(l,q,views,cost.p);break;
      case 8:reduce<8>(l,q,views,cost.p);break;
      default:throw std::runtime_error("Unsupported number of path labels");
    }
    guidance.resize(count);
    peak<<<ceildiv(count,4),128>>>(l,q,count,cost.p,guidance.p,map);
    l.prior=o.path_bonus>0.f?guidance.p:nullptr;
    l.band=1.f/fmaxf(.0001f,q.width*(1.f-std::exp2(q.step)));
    reevaluate<experimental><<<grid,block>>>(l,map);
    GPU(cudaGetLastError());
}
}
