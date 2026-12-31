#include "device.cuh"
#include "pair_vote.hpp"
#include "view_design.hpp"
#include "support_budget.hpp"
#include "reproject.hpp"
#include <climits>
#include "pose.hpp"
namespace {
struct alignas(16) Plane {
    float r,dx,dy,score;
    __device__ float at(float x,float y)const{return r+dx*x+dy*y;}
    __device__ Plane shift(float x,float y)const{return {at(x,y),dx,dy,score};}
};
struct Warp {
    // Homogeneous source pixel: u*du + v*dv + origin + inverse_z * baseline.
    V du,dv,origin,baseline;
    int src;
};
struct Level {
    int w,h,step,iw,ih,ncheck,nsrc;
    const Warp* warps;
    const Camera* cams;
    const float* median;
    float rlow,rhigh,scale;
    V up;int gravity; float window,contrast;
    const unsigned char* local;int tile;
    int budget; float early;
    float aperture,phase,tone,score_start,peaks;
    const float2* prior=nullptr;
    float band=0;
    InfoOptions info;
    __device__ int index(int v,int x,int y)const{return (v*h+y)*w+x;}
    __device__ int clamp_index(int v,int x,int y)const{return index(v,max(0,min(w-1,x)),max(0,min(h-1,y)));}
};
constexpr int LAYERS=2048, BANKS=32;
__constant__ cudaTextureObject_t bank[BANKS];
struct Tex {
    cudaArray_t arrays[BANKS]{};
    cudaTextureObject_t handles[BANKS]{};
    size_t bytes=0;
    ~Tex(){
        for(int i=0;i<BANKS;++i){
            if(handles[i])cudaDestroyTextureObject(handles[i]);
            if(arrays[i])cudaFreeArray(arrays[i]);
        }
        allocated-=bytes;
    }
}; 
__device__ __forceinline__ float texel(int view,float x,float y){
    return tex2DLayered<float>(bank[view/LAYERS],x,y,view%LAYERS);
}
__global__ void downsample(const unsigned char* rgb,unsigned char* img,int iw,int ih,int w,int h,int k,bool color){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=w||y>=h)return;
    int val=0;
    for(int j=0;j<k;++j)for(int i=0;i<k;++i){
        int at=(v*ih+min(y*k+j,ih-1))*iw+min(x*k+i,iw-1);
        if(color){
            const unsigned char* pix=rgb+3ull*at;
            val+=77*pix[0]+150*pix[1]+29*pix[2];
        } else val+=rgb[at]*256;
    }
    img[(v*h+y)*w+x]=(val+128*k*k)/(k*k*256);
}
#include "contrast.cuh"
void make_texture(Tex& t,Data& d,int k,bool color,const Options* options=nullptr,int level=1) {
    int w=ceildiv(d.w,k),h=ceildiv(d.h,k);
    require(d.n<=LAYERS*BANKS && k>=d.rgb_step,"Unsupported image pyramid");
    Gpu<unsigned char> buf(size_t(d.n)*w*h);
    downsample<<<dim3(ceildiv(w,32),ceildiv(h,8),d.n),dim3(32,8)>>>(d.rgb.p,buf.p,d.cw(),d.ch(),w,h,k/d.rgb_step,color);
    if(options)texture_detail::apply(buf,w,h,d.n,*options,level);
    auto desc=cudaCreateChannelDesc<unsigned char>();
    for(int j=0;j*LAYERS<d.n;++j) {
        int base=j*LAYERS, layers=std::min(d.n-base,LAYERS);
        auto extent=make_cudaExtent(w,h,layers);
        GPU(cudaMalloc3DArray(&t.arrays[j],&desc,extent,cudaArrayLayered));
        size_t bytes=size_t(w)*h*layers;
        t.bytes+=bytes;count_buffer(bytes);
        cudaMemcpy3DParms cp{};
        cp.srcPtr=make_cudaPitchedPtr(buf.p+size_t(base)*w*h,w,w,h);
        cp.dstArray=t.arrays[j];cp.extent=extent;cp.kind=cudaMemcpyDeviceToDevice;
        GPU(cudaMemcpy3D(&cp));
        cudaResourceDesc res{};res.resType=cudaResourceTypeArray;res.res.array.array=t.arrays[j];
        cudaTextureDesc spec{};spec.readMode=cudaReadModeNormalizedFloat;spec.filterMode=cudaFilterModeLinear;
        spec.addressMode[0]=spec.addressMode[1]=cudaAddressModeClamp;
        GPU(cudaCreateTextureObject(&t.handles[j],&res,&spec,nullptr));
    }
    GPU(cudaMemcpyToSymbol(bank,t.handles,sizeof(t.handles)));
}
vector<Warp> build_warps(const Scene& s,int ncheck){
    vector<Warp> w;
    w.reserve(s.n()*ncheck);
    for(int i=0;i<s.n();++i){
        Camera a=s.cams[i];
        for(int j=0;j<ncheck;++j) {
            int k=s.sources[i*ncheck+j];Camera b=s.cams[k];
            auto proj=[&](V v){
                V q=b.rotate(v);return V{q.x*b.fx+q.z*b.cx,q.y*b.fy+q.z*b.cy,q.z};
            };
            w.push_back({proj(a.rx*(1.f/a.fx)),proj(a.ry*(1.f/a.fy)),
                proj(a.ray(0,0)),proj(a.center-b.center),k});
        }
    }
    return w;
}
__device__ unsigned mix(unsigned x){
    x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;return x;
}
struct Random {
    unsigned state;
    __device__ float next(){
        state^=state<<13;state^=state>>17;state^=state<<5;return state*0x1p-32f;
    }
    __device__ float noise(){return 2*next()-1.f;}
};

using Id=unsigned long long;
__global__ void seed_points(Level l,const Seed* seeds,const int* offsets,Id* map) {
    int v=blockIdx.x;
    for(int i=offsets[v]+threadIdx.x;i<offsets[v+1];i+=blockDim.x) {
        Seed q=seeds[i];
        if(q.z*.5f>l.median[v] || q.z<l.median[v]*.18f)continue;
        int x=int(q.u/l.step),y=int(q.v/l.step);
        Id val=Id(__float_as_uint(q.quality))<<32 | unsigned(i+1);
        atomicMax(map+l.index(v,x,y),val);
    }
}
__global__ void unpack(Level l,const Seed* seeds,const Id* map,Seed* output){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=l.w*l.h)return;
    i+=blockIdx.y*l.w*l.h;
    unsigned val=unsigned(map[i]);output[i]=val?seeds[val-1]:Seed{};
}
__global__ void flood(Level l,const Seed* in,Seed* out,int jump) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);Seed best{};
    float min_dist=1e20f;
    #pragma unroll
    for(int j=-1;j<=1;++j)for(int k=-1;k<=1;++k){
        Seed q=in[l.clamp_index(v,x+k*jump,y+j*jump)];
        float u=(x+.5f)*l.step-q.u,t=(y+.5f)*l.step-q.v;
        float d=(u*u+t*t+16.f)/(q.quality+.3f);
        if(q.z>0.f && d<min_dist) {min_dist=d;best=q;}
    }
    if(!best.z && jump==1)best={(x+.5f)*l.step,(y+.5f)*l.step,l.median[v],.05f};
    out[i]=best;
}
void populate(Level l,const Scene& s,Gpu<Seed>& out) {
    Gpu<Seed> raw(s.offsets.back());
    if(raw.n)raw.upload(s.seeds.get());
    Gpu<int> off(s.offsets);
    size_t n=size_t(l.w)*l.h*s.n();out.resize(n);
    Gpu<Id> ids(n);ids.zero();
    seed_points<<<s.n(),256>>>(l,raw.p,off.p,ids.p);
    unpack<<<dim3(ceildiv(l.w*l.h,256),s.n()),256>>>(l,raw.p,ids.p,out.p);
    Gpu<Seed> buf(n);
    for(int jump:{32,16,8,4,2,1}){
        flood<<<dim3(ceildiv(l.w,32),ceildiv(l.h,8),s.n()),dim3(32,8)>>>(l,out.p,buf.p,jump);
        std::swap(out.p,buf.p);
    }
}

// Normalized correlation over a small footprint. The local affine warp is
// the analytic derivative of a plane-induced projective transformation.

// The top whole-image neighbors need not see a peripheral facade. Cull and
// rank them per tile, then reuse the chosen sources across the image pyramid.
__global__ void choose(const Camera* cams,const int* graph,const float* median,unsigned char* dst,
                       int iw,int ih,int checks,int sources,int mode,float baseline,int region) {
    __shared__ V dir[64];
    __shared__ float score[64];
    __shared__ int ids[64];
    int j=threadIdx.x,v=blockIdx.z;
    int tile=(v*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    float w=0.f;
    V r{0,0,0};
    if(j<checks){
        Camera c=cams[v],d=cams[graph[v*checks+j]];
        float x=region*blockIdx.x,y=region*blockIdx.y;
        x+=.5f*fminf(region,iw-x);y+=.5f*fminf(region,ih-y);
        V p=c.world(x,y,median[v]);
        V q=d.project(p);
        r=(d.center-p).unit();
        V ray=(c.center-p).unit();
        float ang=r.cross(ray).norm();
        float near=fminf(1.f,ang/baseline);
        float far=fminf(1.f,.45f/fmaxf(ang,.001f));
        float edge=fminf(fminf(q.x,iw-q.x),fminf(q.y,ih-q.y));
        float overlap=fminf(1.f,fmaxf(0.f,.5f+edge/region));
        float scale=q.z/median[v];
        float ranking=(mode==1?1.f:(.15f+.85f*near)*far)*overlap;
        if(mode>1)ranking*=fminf(1.f,fminf(scale,1.f/scale)*1.2f);
        if(scale<.2f || r.dot(ray)<.3f)ranking=0.f;
        w=(.001f+fmaxf(ranking,0.f))/(1+.09f*j);
    }
    dir[j]=r;
    for(int k=0;k<sources;++k){
        score[j]=w;ids[j]=j;
        __syncthreads();
        #pragma unroll
        for(int i=32;i;i>>=1){
            if(j<i && score[j+i]>score[j]){score[j]=score[j+i];ids[j]=ids[j+i];}
            __syncthreads();
        }
        int a=ids[0];
        if(j==0)dst[tile*sources+k]=a;
        if(j==a)w=-1;
        else if(w>0 && mode>=3){
            float d2=(r-dir[a]).norm2();
            w*=fminf(1.f,.15f+d2*(mode==3?75.f:22.f));
        }
        __syncthreads();
    }
}

constexpr int TAPS=13;
__device__ __constant__ float taps_u[TAPS]={-2,0,2,-1,1,-2,0,2,-1,1,-2,0,2};
__device__ __constant__ float taps_v[TAPS]={-2,-2,-2,-1,-1,0,0,0,1,1,2,2,2};
template<bool experimental,int taps=TAPS>
struct Photo {
    static __device__ __forceinline__ int tap(int i){
        if constexpr(taps==13)return i;
        if constexpr(taps==9)return 5*(i/3)+i%3;
        return !i?1:i==4?11:4+i;
    }
    float u,v,mean,energy,tex[taps];
    float shiftx,shifty;
    float2 guide;
    V tensor;
    __device__ void gradient(float gx,float gy){
        tensor=tensor+V{gx*gx,2*gx*gy,gy*gy};
    }
    const unsigned char* choices;
    __device__ void init(Level l,float x,float y,int camera) {
        // Stagger the measurement grid between views, while storing every
        // fitted plane at the original grid center for exact propagation.
        if constexpr(experimental){
        unsigned bits=mix(unsigned(camera)+4573u);
        shiftx=(bits&1?l.phase:-l.phase)/l.scale;
        shifty=(bits&2?l.phase:-l.phase)/l.scale;
        x+=shiftx;y+=shifty;
        }
        u=x; v=y;
        if(l.prior)guide=l.prior[l.clamp_index(camera,int(x/l.step),int(y/l.step))];
        choices=nullptr;
        if(l.local){
            int tw=(l.iw+l.tile-1)/l.tile,th=(l.ih+l.tile-1)/l.tile;
            int tile=(camera*th+max(0,min(int(y)/l.tile,th-1)))*tw+max(0,min(int(x)/l.tile,tw-1));
            choices=l.local+tile*l.nsrc;
        }
        float sum=0;
        #pragma unroll
        for(int i=0;i<taps;++i){
            tex[i]=texel(camera,x*l.scale+l.window*taps_u[tap(i)],y*l.scale+l.window*taps_v[tap(i)])*255.f;
            sum+=tex[i];
        }
        tensor=V{4.f,0.f,4.f};
        if(experimental&&l.aperture>0.f){
            // Four cells of a 3x3 structure tensor, using the same thirteen
            // image fetches as the normalized correlation below.
            #pragma unroll
            for(int j=0;j<2;++j)for(int i=0;i<2;++i){
                int a=5*j+i;
                float g=tex[a+6]-tex[a],h=tex[a+1]-tex[a+5];
                gradient(g+h,g-h);
            }
            tensor=tensor*(1.f/(tensor.x+tensor.z));
        }
        mean=sum*(1.f/taps);energy=0;
        #pragma unroll
        for(int i=0;i<taps;++i){tex[i]-=mean;energy+=tex[i]*tex[i];}
    }
    __device__ __forceinline__ float score(Level l,Plane p,int view) const {
        if(!(p.r>l.rlow && p.r<l.rhigh))return -1.f;
        if(experimental&&l.phase>0.f)p.r=p.at(shiftx,shifty);
        float first=0,second=0,total=0;
        #pragma unroll 1
        for(int j=0;j<l.budget;++j){
            Warp w=l.warps[view*l.ncheck+(choices?choices[j]:j)];
            V h=w.origin+w.du*u+w.dv*v+w.baseline*p.r;
            float iz=__frcp_rn(h.z);
            float x=h.x*iz,y=h.y*iz;
            if(h.z<.25f || x<=2||y<=2||x>=l.iw-2||y>=l.ih-2)continue;
            V a=w.du+w.baseline*p.dx,b=w.dv+w.baseline*p.dy;
            float ax=(a.x-a.z*x)*iz,ay=(a.y-a.z*y)*iz;
            float bx=(b.x-b.z*x)*iz,by=(b.y-b.z*y)*iz;
            float det=ax*by-ay*bx;
            if(det<.18f || det>5.f)continue;
            float sum=0,sq=0,dot=0;
            #pragma unroll
            for(int i=0;i<taps;++i){
                float sx=x*l.scale+ax*(l.window*taps_u[tap(i)])+bx*(l.window*taps_v[tap(i)]);
                float sy=y*l.scale+ay*(l.window*taps_u[tap(i)])+by*(l.window*taps_v[tap(i)]);
                float g=texel(w.src,sx,sy)*255.f-mean;
                sum+=g;sq+=g*g;dot+=g*tex[i];
            }
            float var=fmaxf(0.f,sq-sum*sum*(1.f/taps));
            float ncc=dot*rsqrtf((energy+6.f*l.contrast)*(var+6.f*l.contrast));
            // Penalize very different contrast and intensity without forcing equal exposure.
            float rel=(2*dot)/(energy+var+.001f*sum*sum+12.f*l.contrast);
            float val;
            if constexpr(!experimental){
                float cost=fmaxf(.6f*ncc+.4f*rel-.30f,0.f)*(1.f/.70f);
                val=cost*cost;
            }else{
            float corr=.6f*ncc+.4f*rel;
            if(l.tone>0.f){
                float diff=fmaxf(0.f,energy+sq-2.f*dot);
                float agreement=1.f/(1.f+diff*(1.f/(taps*36.f)));
                corr+=l.tone*(agreement-corr);
            }
            float cost=fmaxf(corr-l.score_start,0.f)*(1.f/(1.f-l.score_start));
            val=cost*cost;
            if(experimental&&l.aperture>0.f){
                // Project the other camera center into the reference view.
                // Motion along an edge contributes little depth information.
                Camera c=l.cams[view];
                V e=c.camera(l.cams[w.src].center);
                float dx=c.fx*e.x+(c.cx-u)*e.z,dy=c.fy*e.y+(c.cy-v)*e.z;
                float energy=tensor.dot(V{dx*dx,dx*dy,dy*dy});
                float fraction=(energy+1.e-6f)/(dx*dx+dy*dy+2.e-6f);
                val*=1.f+l.aperture*(2.f*fraction-1.f);
            }
            }
            total+=val;
            second=fmaxf(second,fminf(first,val));first=fmaxf(first,val);
        }
        float result;
        if constexpr(!experimental)result=.6f*first+.4f*second+.5f*total;
        else result=l.peaks*(.6f*first+.4f*second)+(1.f-.5f*l.peaks)*total;
        if(l.prior){
            float e=l.band*(p.r-guide.x)/guide.x;
            result+=guide.y/(1.f+e*e);
        }
        return result;
    }
    __device__ __forceinline__ void offer(Level l,int view,Plane test,Plane& best)const{
        float s=score(l,test,view);
        if(s>best.score){test.score=s;best=test;}
    }
};

__device__ Plane plane3(Seed a,Seed b,Seed c,float u,float v,float f) {
    float x=b.u-a.u,y=b.v-a.v,z=c.u-a.u,w=c.v-a.v;
    float area=x*w-y*z;
    float r=1.f/a.z,s=1.f/b.z-r,t=1.f/c.z-r;
    float dx=(s*w-y*t)/area,dy=(x*t-s*z)/area;
    if(fabsf(area)<12.f || (dx*dx+dy*dy)*f*f>16.f*r*r)return {-1,0,0,-1};
    return Plane{r,dx,dy,-1}.shift(u-a.u,v-a.v);
}
template<bool experimental>
__global__ void initialize(Level l,const Seed* near,Plane* map) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    float u=(x+.5f)*l.step,t=(y+.5f)*l.step,f=l.cams[v].fx;
    Photo<experimental> ref;ref.init(l,u,t,v);
    Random gen{mix(i+1234567)};
    Seed a=near[i];
    float r=1.f/a.z;
    Plane best{r,0,0,-2};
    ref.offer(l,v,best,best);
    if(l.gravity){
        Camera c=l.cams[v];
        float den=c.ray(a.u,a.v).dot(l.up);
        if(fabsf(den)>.18f){
            Plane flat{r,r*c.rx.dot(l.up)/(c.fx*den),r*c.ry.dot(l.up)/(c.fy*den),-1};
            ref.offer(l,v,flat.shift(u-a.u,t-a.v),best);
        }
    }
    // The seed and nearby tracks propose different tangent planes.
    #pragma unroll 1
    for(int j=0;j<7;++j){
        float k=(j%3==0?4.f:j%3==1?9.f:16.f);
        Seed b=near[l.clamp_index(v,x+__float2int_rn(k*gen.noise()),y+__float2int_rn(k*gen.noise()))];
        Seed c=near[l.clamp_index(v,x+__float2int_rn(k*gen.noise()),y+__float2int_rn(k*gen.noise()))];
        Plane p=plane3(a,b,c,u,t,f);
        if(p.r<0){
            float q=1.f/b.z;
            p=Plane{q,gen.noise()*q/f,gen.noise()*q/f,-1}.shift(u-b.u,t-b.v);
        }
        ref.offer(l,v,p,best);
    }
    map[i]=best;
}
#include "planes.cuh"
#include "pathvolume.cuh"
template<bool experimental>
__global__ void upsample(Level l,const Plane* previous,int prev_w,int prev_h,Plane* map,int first=0) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z+first;
    if(x>=l.w||y>=l.h)return;
    Photo<experimental> ref;ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    Plane best{1.f/l.median[v],0,0,-1};
    #pragma unroll 1
    for(int j=0;j<4;++j) {
        int a=min(prev_w-1,max(0,x/2+((j&1)?((x&1)?1:-1):0)));
        int b=min(prev_h-1,max(0,y/2+((j&2)?((y&1)?1:-1):0)));
        Plane p=previous[(v*prev_h+b)*prev_w+a].shift((x-2*a-.5f)*l.step,(y-2*b-.5f)*l.step);
        ref.offer(l,v,p,best);
    }
    map[l.index(v-first,x,y)]=best;
}
__device__ __constant__ int dirx[8]={1,-1,0,0,1,-1,-1,1};
__device__ __constant__ int diry[8]={0,0,1,-1,1,1,-1,-1};
template<bool experimental>
__global__ void propagate(Level l,const Plane* input,Plane* output,int sweep,int jump,float noise,int first=0) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z+first;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v-first,x,y);
    Plane best=input[i];
    // A confident parent has already won the cross-scale competition.
    // Spend additional propagation on the ambiguous rays.
    if(l.early>0 && best.score>=l.early){output[i]=best;return;}
    Photo<experimental> ref;ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    Random gen{mix(l.index(v,x,y)+6216713u*(sweep+1))};
    #pragma unroll 1
    for(int j=0;j<4;++j){
        int k=j+((sweep&1)*4);
        int dx=min(l.w-1-x,max(-x,dirx[k]*jump)),dy=min(l.h-1-y,max(-y,diry[k]*jump));
        Plane q=input[i+dx+dy*l.w].shift(-dx*l.step,-dy*l.step);
        ref.offer(l,v,q,best);
    }
    if(l.gravity){
        Camera c=l.cams[v];
        float den=c.ray(ref.u,ref.v).dot(l.up);
        if(fabsf(den)>.18f){
            Plane flat{best.r,best.r*c.rx.dot(l.up)/(c.fx*den),best.r*c.ry.dot(l.up)/(c.fy*den),-1};
            ref.offer(l,v,flat,best);
        }
    }
    float r=best.r, w=r/l.cams[v].fx;
    Plane q=best;
    q.r+=gen.noise()*noise*w*l.step;
    ref.offer(l,v,q,best);
    q=best;
    q.dx+=gen.noise()*w;
    q.dy+=gen.noise()*w;
    ref.offer(l,v,q,best);
    q=best;
    q.r+=gen.noise()*w*l.step*1.8f;
    q.dx+=gen.noise()*.25f*w;
    q.dy+=gen.noise()*.25f*w;
    ref.offer(l,v,q,best);
    output[i]=best;
}
template<class Reference>
__device__ __forceinline__ Plane parabolic(Level l,const Reference& ref,Plane p,int v,float step){
    // Local quadratic fit near the maximum. The radius is in disparity pixels.
    float dr=p.r*l.step*step/l.cams[v].fx;
    Plane a=p,b=p;a.r-=dr;b.r+=dr;
    float left=ref.score(l,a,v),right=ref.score(l,b,v);
    float curvature=2*p.score-left-right;
    if(p.score>left && p.score>right && curvature>1.e-4f) {
        p.r+=.5f*dr*(right-left)/curvature;
    }else if(left>p.score && left>=right){p.r=a.r;p.score=left;}
    else if(right>p.score){p.r=b.r;p.score=right;}
    return p;
}
#include "lift.cuh"
#include "parallax.cuh"
#include "proposals.cuh"
template<bool experimental>
__global__ void refine(Level l,Plane* map,float step,int first=0) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z+first;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v-first,x,y);
    Plane p=map[i];
    Photo<experimental> ref;ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    p=parabolic(l,ref,p,v,step);
    map[i]=p;
}
// Geometric re-ranking is a Jacobi pass. No candidate can improve its own
// score by changing source evidence earlier in the same pass.
__device__ float agree(Level l,const Plane* map,int view,float u,float v,Plane p,float tol){
    if(!(p.r>l.rlow && p.r<l.rhigh))return 0.f;
    float total=0;
    #pragma unroll 1
    for(int j=0;j<l.ncheck;++j){
        Warp w=l.warps[view*l.ncheck+j];
        V h=w.origin+w.du*u+w.dv*v+w.baseline*p.r;
        float iz=__frcp_rn(h.z), a=h.x*iz, b=h.y*iz;
        if(h.z<.3f || a<0 || b<0 || a>=l.iw || b>=l.ih)continue;
        int x=int(a/l.step),y=int(b/l.step);
        Plane q=map[l.index(w.src,x,y)];
        float r=q.at(a-(x+.5f)*l.step,b-(y+.5f)*l.step);
        float e=(r*h.z-p.r)/(p.r*tol);
        if(fabsf(e)<1.f){
            float conf=fminf(1.f,fmaxf(0.f,q.score));
            total+=conf*(1-e*e)/(1+5*e*e);
        }
    }
    return __log2f(1.f+total);
}
template<bool experimental>
__global__ void consensus(Level l,const Plane* in,Plane* out,int sweep,int stride,float tol,float gain){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    float u=(x+.5f)*l.step,t=(y+.5f)*l.step;
    Photo<experimental> ref;ref.init(l,u,t,v);
    Plane best=in[i];
    float score=best.score+gain*agree(l,in,v,u,t,best,tol);
    #pragma unroll 1
    for(int j=0;j<4;++j) {
        int k=j+((sweep&1)*4);
        int dx=min(l.w-1-x,max(-x,dirx[k]*stride)),dy=min(l.h-1-y,max(-y,diry[k]*stride));
        Plane p=in[i+dx+dy*l.w].shift(-dx*l.step,-dy*l.step);
        p.score=ref.score(l,p,v);
        if(p.score<.01f)continue;
        float cost=p.score+gain*agree(l,in,v,u,t,p,tol);
        if(cost>score){best=p;score=cost;}
    }
    out[i]=best;
}
template<class Source>
__device__ void check_plane(Level l,Source input,float* depth,float* confidence,int votes,
                            float tol,float min_score,int i,int v,float u,float t,Plane p) {
    depth[i]=0;confidence[i]=0;
    if(p.score<min_score || p.r<=l.rlow)return;
    int count=0;
    float total=0,adjust=0;
    for(int j=0;j<l.ncheck;++j) {
        Warp w=l.warps[v*l.ncheck+j];
        V h=w.origin+w.du*u+w.dv*t+w.baseline*p.r;
        float iz=1.f/h.z, a=h.x*iz,b=h.y*iz;
        if(h.z<.3f || a<0 || a>=l.iw || b<0 || b>=l.ih)continue;
        int sx=int(a/l.step),sy=int(b/l.step);
        Plane q=input[l.index(w.src,sx,sy)];
        if(q.score<min_score*.5f)continue;
        float r=q.at(a-(sx+.5f)*l.step,b-(sy+.5f)*l.step);
        float residual=r*h.z/p.r-1.f;
        if(fabsf(residual)>=tol) continue;
        float zratio=1.f-w.baseline.z*p.r*iz;
        if(zratio<.25f)continue;
        float weight=1.f/(1+9.f*residual*residual/(tol*tol));
        total+=weight;adjust+=weight*residual/zratio;
        count++;
    }
    if(count>=votes) {
        depth[i]=1.f/(p.r*(1+adjust/(2+total)));
        confidence[i]=(.35f+fminf(2.5f,total))*(.5f+fminf(1.5f,p.score));
    }
}
// Encode the derivatives of inverse depth with respect to the normalized
// camera ray. The relative slopes do not depend on the units of the scene.
__global__ void encode_slopes(Level l,const Plane* map, short2* slopes){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    Plane p=map[i];Camera c=l.cams[v];
    float a=4096.f/fmaxf(p.r,1.e-9f);
    slopes[i]=make_short2(__float2int_rn(fminf(32767.f,fmaxf(-32767.f,c.fx*p.dx*a))),
                          __float2int_rn(fminf(32767.f,fmaxf(-32767.f,c.fy*p.dy*a))));
}
__global__ void validate(Level l,const Plane* input,float* depth,float* confidence,int votes,float tol,float min_score){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    check_plane(l,input,depth,confidence,votes,tol,min_score,i,v,(x+.5f)*l.step,(y+.5f)*l.step,input[i]);
}
// Full camera resolution using the same fitted planes. Evaluate hypotheses
// directly at the new camera rays. No full-size ping-pong plane buffer.
template<bool experimental>
__global__ void densify(Level l,const Plane* input,float* depth,float* confidence,
                        int votes,float tol,float min_score,int mode,float radius) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.iw||y>=l.ih)return;
    int i=(v*l.ih+y)*l.iw+x,px=x/l.step,py=y/l.step;
    float u=x+.5f,t=y+.5f;
    int sx=u>(px+.5f)*l.step?1:-1,sy=t>(py+.5f)*l.step?1:-1;
    Plane best=input[l.index(v,px,py)].shift(u-(px+.5f)*l.step,t-(py+.5f)*l.step);
    if(mode>=2){
        Photo<experimental> ref;ref.init(l,u,t,v);
        best.score=ref.score(l,best,v);
        #pragma unroll 1
        for(int j=1;j<=3;++j){
            int a=px+sx*(j&1),b=py+sy*(j>>1);
            if(a>=0&&a<l.w&&b>=0&&b<l.h){
                Plane p=input[l.index(v,a,b)].shift(u-(a+.5f)*l.step,t-(b+.5f)*l.step);
                ref.offer(l,v,p,best);
            }
        }
        if(mode>=3 && best.score>.02f){
            Plane a=best,b=best;
            float dr=best.r*l.step*radius/l.cams[v].fx;
            a.r-=dr;b.r+=dr;
            a.score=ref.score(l,a,v);b.score=ref.score(l,b,v);
            float curv=2*best.score-a.score-b.score;
            if(best.score>a.score&&best.score>b.score&&curv>1.e-4f)
                best.r+=.5f*dr*(b.score-a.score)/curv;
            else if(a.score>best.score&&a.score>=b.score)best=a;
            else if(b.score>best.score)best=b;
        }
    }
    check_plane(l,input,depth,confidence,votes,tol,min_score,i,v,u,t,best);
}
#include "triangulate.cuh"
#include "polish.cuh"
#include "view_design.cuh"
#include "subpixel.cuh"
#include "transfer.cuh"
#include "retain.cuh"
#include "ground.cuh"
#include "select.cuh"
void plane_file(const Scene& s,Gpu<Plane>& planes,fs::path dir,bool save) {
    fs::path path=dir/"planes.bin";
    vector<Plane> buffer(1<<20);
    if(save){
        std::ofstream f(path,std::ios::binary);f.exceptions(std::ios::failbit|std::ios::badbit);
        for(size_t i=0;i<planes.n;i+=buffer.size()){
            size_t n=std::min(planes.n-i,buffer.size())*sizeof(Plane);
            GPU(cudaMemcpy(buffer.data(),planes.p+i,n,cudaMemcpyDeviceToHost));
            f.write(reinterpret_cast<const char*>(buffer.data()),n);
        }
    }else{
        std::ifstream names(dir/"views.txt");
        for(auto& n:s.names){string line;std::getline(names,line);require(n==line,"Wrong replay views");}
        require(fs::file_size(path)==planes.size(),"Wrong replay dimensions");
        std::ifstream f(path,std::ios::binary);f.exceptions(std::ios::failbit|std::ios::badbit);
        for(size_t i=0;i<planes.n;i+=buffer.size()){
            size_t n=std::min(planes.n-i,buffer.size())*sizeof(Plane);
            f.read(reinterpret_cast<char*>(buffer.data()),n);
            GPU(cudaMemcpy(planes.p+i,buffer.data(),n,cudaMemcpyHostToDevice));
        }
    }
}
#include "anchors.cuh"
#include "measured.cuh"
} // namespace

namespace warpfit {
void adjust(const Scene&,Data&,Level,const Plane*,const Options&,Record&);
}
template<bool experimental>
void match_impl(Scene& s,Data& data,Depth& d,const Options& o,Record& rec) {
    Timer t;
    Gpu<Warp> warps(build_warps(s,o.ncheck));
    Gpu<float> med(s.median);
    Gpu<unsigned char> local;
    if(o.local || o.adaptive){
        int nx=ceildiv(s.w,o.tile),ny=ceildiv(s.h,o.tile);
        local.resize(size_t(s.n())*nx*ny*o.nsrc);
        choose<<<dim3(nx,ny,s.n()),64>>>(data.cams.p,data.sources.p,med.p,local.p,s.w,s.h,o.ncheck,o.nsrc,o.local,o.parallax,o.tile);
        rec.stage("local_views",t);
    }
    Gpu<Plane> map,prior;
    Level l{};
    int prev_w=0,prev_h=0;
    dim3 block(16,8);
    int start=o.scout?16:8;
    for(int step=start;step>=o.scale;step/=2) {
        if(!o.replay.empty() && step!=o.scale)continue;
        int w=ceildiv(s.w,step),h=ceildiv(s.h,step);
        size_t count=size_t(w)*h*s.n();
        require(count<INT_MAX,"Too many pixels");
        dim3 grid(ceildiv(w,block.x),ceildiv(h,block.y),s.n());
        int k=step/2;
        Tex tex;
        Gpu<float2> guidance;
        if(o.replay.empty())make_texture(tex,data,k,o.color,&o,step);
        l={w,h,step,s.w,s.h,o.ncheck,o.nsrc,warps.p,data.cams.p,med.p,
           1.f/std::max(o.zmax*1.6f,7.f*o.length_unit),1.f/o.zmin,1.f/k,s.up,o.gravity,o.window,o.contrast,local.p,o.tile,
           step==2&&o.fine_src ? o.fine_src : step==4&&o.mid_src ? o.mid_src : o.nsrc,
           step<=o.early_level?o.early:0.f,o.aperture,o.phase,o.tone,o.score_start,o.peaks};
        l.info=o.info;
        if(step>=8 && o.wide>0)l.window=o.wide;
        if(step==2 && o.narrow>0)l.window=o.narrow;
        if(!o.replay.empty()){
            map.resize(count);plane_file(s,map,o.replay,false);rec.stage("read_planes",t);break;
        }
        string suffix=std::to_string(step);
        rec.stage("pyramid_"+suffix,t);
        if(step==start){
            Gpu<Seed> seeds;
            const bool seeded=!o.pose_only&&s.offsets.back()>0;
            if(seeded)populate(l,s,seeds);
            map.resize(count);
            rec.stage("seeds",t);
            if(seeded)initialize<experimental><<<grid,block>>>(l,seeds.p,map.p);
            if(o.paths)paths::solve<experimental>(l,map.p,guidance,grid,block,o);
            else if(o.scout)sweep_planes<experimental><<<grid,block>>>(l,map.p,o.scout,o.zmin,o.zmax,false);
            else if(o.planes>0)sweep_planes<experimental><<<grid,block>>>(l,map.p,o.planes,o.zmin,o.zmax,seeded);
            rec.stage("initialize",t);
        }else{
            Gpu<Plane> prev(std::move(map));
            map.resize(count);
            if(o.lift && step==o.scale){
                if(o.info.mode&2)switch(o.lift_patch){
                    case 5:lift<5,true><<<grid,block>>>(l,prev.p,prev_w,prev_h,map.p,o.lift,o.refine);break;
                    case 9:lift<9,true><<<grid,block>>>(l,prev.p,prev_w,prev_h,map.p,o.lift,o.refine);break;
                    case 13:lift<13,true><<<grid,block>>>(l,prev.p,prev_w,prev_h,map.p,o.lift,o.refine);break;
                }else switch(o.lift_patch){
                    case 5:lift<5><<<grid,block>>>(l,prev.p,prev_w,prev_h,map.p,o.lift,o.refine);break;
                    case 9:lift<9><<<grid,block>>>(l,prev.p,prev_w,prev_h,map.p,o.lift,o.refine);break;
                    case 13:lift<13><<<grid,block>>>(l,prev.p,prev_w,prev_h,map.p,o.lift,o.refine);break;
                }
            }else upsample<experimental><<<grid,block>>>(l,prev.p,prev_w,prev_h,map.p);
            if(step==8 && o.scout && o.planes>0)
                sweep_planes<experimental><<<grid,block>>>(l,map.p,o.planes,o.zmin,o.zmax,true);
            rec.stage("upsample_"+suffix,t);
        }
        int passes=step==16?o.scout_passes:step==8?o.coarse:(step==4?o.mid:o.fine);
        if(passes>0) {
            Gpu<Plane> next(count);
            for(int j=0;j<passes;++j){
                int jump=(passes-j<=1)?1:(j%4==0?3:j%4==1?1:j%4==2?5:1);
                propagate<experimental><<<grid,block>>>(l,map.p,next.p,j,jump,(j<2?12.f:5.f));
                std::swap(map.p,next.p);
            }
            rec.stage("propagate_"+suffix,t);
        }
        if(o.refine>0 && !(o.lift && step==o.scale)){
            refine<experimental><<<grid,block>>>(l,map.p,o.refine);rec.stage("refine_"+suffix,t);
        }
        if(o.consensus>0 && step>=o.consensus_step){
            Gpu<Plane> next(count);
            for(int j=0;j<o.consensus;++j){
                int stride=(o.consensus-1-j)%3==0?1:((j&1)?2:4);
                consensus<experimental><<<grid,block>>>(l,map.p,next.p,j,stride,o.tolerance*(step*.25f+.5f),o.geo_gain);
                std::swap(map.p,next.p);
            }
            rec.stage("consensus_"+suffix,t);
        }
        if(o.transfer && step>=o.transfer_min && step<=o.transfer_max){
            Level test=l;
            if(o.transfer_window>0)test.window=o.transfer_window;
            TransferOptions cfg{o.tolerance*o.transfer_tol*(step*.25f+.5f),o.transfer_gain,o.transfer_free,
                o.transfer_trust,o.transfer_stop,o.transfer_stride};
            Gpu<Plane> temp(count);
            for(int j=0;j<o.transfer;++j){
                transfer<experimental><<<grid,block>>>(test,map.p,temp.p,cfg,j);
                std::swap(map.p,temp.p);
            }
            rec.stage("transfer_"+suffix,t);
        }
        if(o.retain>0 && step==o.prior_level){
            Gpu<float> z(count),wgt(count);
            validate<<<grid,block>>>(l,map.p,z.p,wgt.p,o.retain_votes,o.tolerance*o.retain_tol,o.photo);
            prior.resize(count);
            bank_planes<<<ceildiv(count,256),256>>>(map.p,prior.p,z.p,wgt.p,count);
            rec.stage("save_prior",t);
        }
        if(o.dense && step==o.scale){
            d.init(s.w,s.h,s.n(),1);d.conf.resize(d.z.n);
            densify<experimental><<<dim3(ceildiv(s.w,block.x),ceildiv(s.h,block.y),s.n()),block>>>(
                l,map.p,d.z.p,d.conf.p,o.votes,o.tolerance,o.photo,o.dense,o.refine);
            rec.stage("full_resolution",t);
        }
        if(o.adaptive && (step>o.scale||(o.adaptive>=5&&o.subpixel_batch))){
            rerank<<<dim3(ceildiv(s.w,o.tile),ceildiv(s.h,o.tile),s.n()),64>>>(
                l,map.p,local.p,o.adaptive,o.parallax,o.diversity,o.tolerance*.5f*step);
            rec.stage("rerank_"+suffix,t);
        }
        if(l.prior){
            l.prior=nullptr;
            paths::reevaluate<experimental><<<grid,block>>>(l,map.p);
            rec.stage("path_release",t);
        }
        if(o.refine_views && step==o.refine_at){
            anchors::reduce(s,data,l,map,warps,med,local,o,rec);
            t=Timer{};
        }
        if(o.pair_measured && step==(o.refine_views?o.refine_at:8)){
            l.median=med.p;
            measured::reroute(s,data,l,map,warps,local,o,rec);
            t=Timer{};
        }
        if(o.sensor_weight && step==o.sensor_step){
            l.cams=data.cams.p;
            warpfit::adjust(s,data,l,map.p,o,rec);
            t=Timer{};
        }
        prev_w=w;prev_h=h;
    }
    if(o.subpixel_batch){
        subpixel<experimental>(s,data,d,o,rec,l,map);
        return;
    }
    if(o.dump_depth){plane_file(s,map,o.out,true);rec.stage("write_planes",t);}
    if(o.dense)return;
    d.init(s.w,s.h,s.n(),o.scale);d.conf.resize(d.z.n);
    dim3 grid(ceildiv(l.w,block.x),ceildiv(l.h,block.y),s.n());
    if(o.triangulate){
        RayFit fit{o.triangulate,o.votes,o.tolerance,o.photo,o.roundtrip,o.plane_gain,o.opposition,o.support_power};
        if(o.triangulate==1)triangulate_rays<1><<<grid,block>>>(l,map.p,d.z.p,d.conf.p,fit);
        else triangulate_rays<4><<<grid,block>>>(l,map.p,d.z.p,d.conf.p,fit);
    }else validate<<<grid,block>>>(l,map.p,d.z.p,d.conf.p,o.votes,o.tolerance,o.photo);
    if(o.plane_fusion && !o.derive_planes){
        d.slope.resize(d.z.n);
        encode_slopes<<<dim3(ceildiv(l.w,block.x),ceildiv(l.h,block.y),s.n()),block>>>(l,map.p,d.slope.p);
    }
    rec.stage("vote",t);
    if(o.retain>0){
        require(prior.p!=nullptr,"No multiscale prior");
        recover<<<dim3(ceildiv(l.w,block.x),ceildiv(l.h,block.y),s.n()),block>>>(
            l,map.p,prior.p,o.prior_level,o.retain,o.retain_mode,d.z.p,d.conf.p);
        rec.stage("recover_prior",t);
    }
    if(o.ground){map.clear();prior.clear();ground_level<experimental>(s,data,d,o,l,rec);}
}

void match(Scene& s,Data& data,Depth& d,const Options& o,Record& rec) {
    if(o.aperture!=0 || o.phase!=0 || o.tone!=0 || o.score_start!=.3f || o.peaks!=1.f)
        match_impl<true>(s,data,d,o,rec);
    else match_impl<false>(s,data,d,o,rec);
}

#include "rectify.cuh"
#include "sensor.cuh"
