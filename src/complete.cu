#include "device.cuh"
namespace {
struct Frame {
    const Camera* cams;
    const float *z,*conf;
    int step,w,h;
    V up;
    float weight,zmin,zmax;
    int mode;
    __device__ int at(int x,int y,int v)const{return (v*h+y)*w+x;}
    __device__ bool valid(int x,int y)const{return x>=0 && y>=0 && x<w && y<h;}
};
// Eight lines through the unknown pixel. A pair of endpoints contributes
// a perspective-correct depth only if both points plausibly share a surface.
__device__ __constant__ int delta_x[]={1,0,1,1,2,1,2,1};
__device__ __constant__ int delta_y[]={0,1,1,-1,1,2,-1,-2};
__device__ __constant__ int offsets[]={1,2,3,4,5,7,9,12,16,21,28,37,49,65,86,114,151,200,265};
struct Proposal {float r,w;};
__device__ Proposal interpolate(const Frame& a,int x,int y,int v,int j,int length) {
    int dx=delta_x[j],dy=delta_y[j];
    int lo=0,hi=0;
    float za=0,zb=0;
    for(int k=0;k<length;++k) {
        int l=offsets[k];
        if(!lo) {
            if(!a.valid(x-dx*l,y-dy*l))return {};
            int at=a.at(x-dx*l,y-dy*l,v);
            float q=a.z[at];
            if(q>a.zmin && a.conf[at]>.22f){za=q;lo=l;}
        }
        if(!hi) {
            if(!a.valid(x+dx*l,y+dy*l))return {};
            int at=a.at(x+dx*l,y+dy*l,v);
            float q=a.z[at];
            if(q>a.zmin && a.conf[at]>.22f){zb=q;hi=l;}
        }
        if(lo && hi)break;
    }
    if(!lo||!hi)return {};
    Camera c=a.cams[v];
    float len=(lo+hi)*a.step*sqrtf(float(dx*dx+dy*dy))/c.fx;
    float gradient=fabsf(za-zb)/fminf(za,zb);
    float slope=max(0.f,gradient-.006f)/len;
    if(slope>2.f)return {};
    float r=(hi/za+lo/zb)/(lo+hi);
    float w=(1.f+float(min(hi,lo))/max(hi,lo))/(1.f+8*len+slope*slope);
    if(a.mode>=2){
        V ray=c.ray((x+.5f)*a.step,(y+.5f)*a.step);
        float k=ray.dot(a.up);
        float d=(a.up.dot(c.rx)*(dx*a.step/c.fx)+a.up.dot(c.ry)*(dy*a.step/c.fy));
        float err=fabsf(za*(k-lo*d)-zb*(k+hi*d))*r;
        if(err<.008f+.07f*len)w*=1.8f;
        else if(len>.15f)w*=.25f;
    }
    return {r,w};
}
__global__ void fill(Frame a,float* out,float* weight) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(!a.valid(x,y))return;
    int i=a.at(x,y,v);
    out[i]=a.z[i];weight[i]=a.conf[i];
    if(a.z[i]>0)return;
    Proposal p[8];
    #pragma unroll
    for(int k=0;k<8;++k)p[k]=interpolate(a,x,y,v,k,a.mode==1?11:16);
    float best=0,r=0;
    #pragma unroll
    for(int k=0;k<8;++k){
        if(p[k].w==0)continue;
        float w=0,sum=0;
        int consensus=0;
        #pragma unroll
        for(int j=0;j<8;++j){
            float delta=(p[j].r-p[k].r)/p[k].r;
            if(fabsf(delta)<.015f && p[j].w>0) {
                float vote=p[j].w/(1+25000.f*delta*delta);
                sum+=vote*p[j].r;w+=vote;++consensus;
            }
        }
        if(consensus>=2 && w>best){best=w;r=sum/w;}
    }
    if(best>0 && r>1.f/a.zmax){
        out[i]=1.f/r;
        weight[i]=a.weight*min(2.f,.3f+best*.16f);
    }
}
// Weighted local regression in inverse depth. Downweight distant samples
// and strong relative discontinuities, retaining depth ramps across walls.
__global__ void smooth(Frame a,float* out) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(!a.valid(x,y))return;
    int i=a.at(x,y,v);
    float z=a.z[i];out[i]=z;if(z<=0)return;
    float xx=.2f,xy=0,yy=.2f,xs=0,ys=0,ws=0,xz=0,yz=0,zs=0;
    #pragma unroll
    for(int dy=-2;dy<=2;++dy){
        #pragma unroll
        for(int dx=-2;dx<=2;++dx){
            if(!a.valid(x+dx,y+dy))continue;
            int j=i+dx+dy*a.w;
            float t=a.z[j];
            if(t<=0)continue;
            float residual=z/t-1.f;
            if(fabsf(residual)>.012f)continue;
            float w=fminf(2.f,a.conf[j])/(1.f+.3f*(dx*dx+dy*dy)+30000*residual*residual);
            xx+=dx*dx*w;xy+=dx*dy*w;yy+=dy*dy*w;
            xs+=dx*w;ys+=dy*w;ws+=w;
            xz+=dx*residual*w;yz+=dy*residual*w;zs+=residual*w;
        }
    }
    V ab=V{xx,xy,xs}.cross(V{xy,yy,ys});
    float d=ab.dot({xs,ys,ws});
    if(d>1e-8f)out[i]=z/(1+ab.dot({xz,yz,zs})/d);
}
}
void complete(const Scene& s,Data& data,Depth& d,const Options& o,Record& rec){
    Timer t;
    require(d.conf.n==d.z.n,"Completion requires photo confidence");
    Gpu<float> tmp(d.z.n);
    Frame a{data.cams.p,d.z.p,d.conf.p,d.step,d.w,d.h,s.up,o.fill_weight,o.zmin,o.zmax,o.complete};
    dim3 grid(ceildiv(d.w,16),ceildiv(d.h,8),s.n()),block(16,8);
    if(o.complete){
        Gpu<float> w(d.conf.n);
        fill<<<grid,block>>>(a,tmp.p,w.p);
        std::swap(d.z.p,tmp.p);std::swap(d.conf.p,w.p);
    }
    for(int i=0;i<o.smooth;++i){
        a.z=d.z.p;a.conf=d.conf.p;
        smooth<<<grid,block>>>(a,tmp.p);
        std::swap(d.z.p,tmp.p);
    }
    rec.stage("complete",t);
}

#include "bridge.cuh"
#include "tiles.cuh"

#include "relay.cuh"
