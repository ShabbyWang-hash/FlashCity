// Use the converged parent disparity map to schedule geometric checks.
// No RGB, labels, ground truth or additional fine-depth buffer is needed.
namespace design_gpu {
using namespace view_design;
constexpr int side=3,probes=side*side;
// Nine nonzero lanes in the first half warp. Pad columns to keep
// the transposed reads of the pilot scores in distinct shared banks.
__device__ inline float pilot_sum(float x){
    #pragma unroll
    for(int k=8;k>0;k/=2)x+=__shfl_down_sync(0xffffffff,x,k,16);
    return x;
}
template<int threads,bool adapt>
__global__ void plan(Level l,const Plane* map,unsigned char* order,int budget,int trained,
                     float angle,float tol,DesignOptions o,unsigned* aggregate){
    __shared__ float value[probes][threads+1];
    __shared__ float seen[probes];
    __shared__ Direction direction[threads];
    __shared__ Choice partial[2];
    int j=threadIdx.x,v=blockIdx.z;
    int left=blockIdx.x*l.tile,top=blockIdx.y*l.tile;
    int width=min(l.iw-left,l.tile),height=min(l.ih-top,l.tile);
    int tile=tile_id(v,l.iw,l.ih,l.tile,left,top);
    if(j<probes)seen[j]=o.prior;
    bool available=j<l.ncheck;
    if(available){
        Warp w=l.warps[v*l.ncheck+j];
        Camera ref=l.cams[v],src=l.cams[w.src];
        float cost=1.f/(1.f+o.rank*j);
        for(int a=0;a<trained;++a)if(l.local[tile*l.nsrc+a]==j)cost*=o.reuse;
        float total=0,depth=0;
        #pragma unroll 1
        for(int k=0;k<probes;++k){
            int x=min(l.w-1,(left+int((k%side+.5f)*width/side))/l.step);
            int y=min(l.h-1,(top+int((k/side+.5f)*height/side))/l.step);
            float u=(x+.5f)*l.step,t=(y+.5f)*l.step;
            Plane sample=map[l.index(v,x,y)];
            float r=sample.r;
            if(!(r>l.rlow&&r<l.rhigh&&sample.score>.05f))r=1.f/l.median[v];
            V h=w.origin+w.du*u+w.dv*t+w.baseline*r;
            float a=h.x/h.z,b=h.y/h.z;
            float e=0;
            if(h.z>.3f&&a>1&&a<l.iw-1&&b>1&&b<l.ih-1){
                V p=ref.world(u,t,1.f/r);
                V ray=(ref.center-p).unit(),eye=(src.center-p).unit();
                float sine=ray.cross(eye).norm();
                float angular=fminf(1.f,sine/angle)*fminf(1.f,.54f/fmaxf(.001f,sine));
                float footprint=fminf(1.f,1.25f*fminf(h.z,1.f/h.z));
                int ix=int(a/l.step),iy=int(b/l.step);
                Plane q=map[l.index(w.src,ix,iy)];
                float z=q.at(a-(ix+.5f)*l.step,b-(iy+.5f)*l.step);
                float d=(z*h.z/r-1.f)/tol;
                float consistent=fminf(1.f,fmaxf(0.f,q.score))/(1.f+d*d);
                float front=fminf(1.f,fmaxf(.0f,1.56f*ray.dot(eye)));
                e=cost*front*angular*footprint*(1.f-o.agree+o.agree*consistent);
                total+=e;depth+=e/r;
            }
            value[k][j]=e;
        }
        float z=total>1.e-6f?depth/total:l.median[v];
        V p=ref.world(left+.5f*width,top+.5f*height,z);
        direction[j]=tangent(ref,(ref.center-p).unit(),(src.center-p).unit(),angle,total/probes);
    }
    Resolution information;
    __syncthreads();
    float target=0.f;
    int stop=budget;
    Chance prefix;
    if constexpr(adapt){
        Chance full;
        if(j<probes){
            #pragma unroll 1
            for(int k=0;k<l.ncheck;++k)full.add(o.response*value[j][k]);
        }
        target=o.target*pilot_sum(full.pair());
    }
    #pragma unroll 1
    for(int a=0;a<budget;++a){
        float gain=-1.f;
        if(available){
            float cover=0;
            #pragma unroll
            for(int k=0;k<probes;++k)cover+=__log2f(1.f+value[k][j]/seen[k]);
            gain=cover/probes+o.weight*__log2f(information.ratio(direction[j]));
        }
        Choice best{gain,j};
        #pragma unroll
        for(int d=16;d>0;d/=2){
            float u=__shfl_xor_sync(0xffffffff,best.utility,d);
            int id=__shfl_xor_sync(0xffffffff,best.j,d);
            best.consider(u,id);
        }
        if constexpr(threads>32){
            if(!(j&31))partial[j>>5]=best;
            __syncthreads();
            best.consider(partial[1-(j>>5)].utility,partial[1-(j>>5)].j);
            __syncthreads();
        }
        __syncwarp();
        int selected=best.j;
        if(!j)order[tile*(budget+1)+a+1]=selected;
        if(j<probes){
            float contribution=value[j][selected];
            seen[j]+=contribution;
            if constexpr(adapt)prefix.add(o.response*contribution);
        }
        if constexpr(adapt){
            float benefit=pilot_sum(prefix.pair());
            if(!j&&a+1>=o.floor&&benefit>=target)stop=min(stop,a+1);
        }
        if(j==selected)available=false;
        information.add(direction[selected]);
        __syncthreads();
    }
    if(!j){
        order[tile*(budget+1)]=stop;
        if constexpr(adapt)if(aggregate)atomicAdd(aggregate,unsigned(stop));
    }
}
template<bool adapt>
void launch(Level l,const Plane* map,Gpu<unsigned char>& storage,int views,const Options& o,unsigned* aggregate){
    int nx=ceildiv(l.iw,l.tile),ny=ceildiv(l.ih,l.tile);
    size_t count=size_t(nx)*ny*views*(o.vote_budget+1);
    require(count<INT_MAX,"Too many tiled validation cameras");
    storage.resize(count);
    dim3 grid(nx,ny,views);
    float tau=o.tolerance*o.design.band;
    int trained=o.subpixel_src?o.subpixel_src:l.budget;
    if(l.ncheck<=32)plan<32,adapt><<<grid,32>>>(l,map,storage.p,o.vote_budget,trained,o.parallax,tau,o.design,aggregate);
    else plan<64,adapt><<<grid,64>>>(l,map,storage.p,o.vote_budget,trained,o.parallax,tau,o.design,aggregate);
    GPU(cudaGetLastError());
}
void schedule(Level l,const Plane* map,Gpu<unsigned char>& storage,int views,const Options& o,unsigned* aggregate=nullptr){
    if(o.design.target>0.f)launch<true>(l,map,storage,views,o,aggregate);
    else launch<false>(l,map,storage,views,o,aggregate);
}
}
