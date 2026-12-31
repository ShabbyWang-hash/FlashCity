#include "chart_plane.hpp"
// Fit planes from the confident observations in each photo. Transfer only
// into holes, consulting independent photographs before any fill is applied.
// Each 16 x 16 sample tile is summarized by an inverse-depth affine chart.
// The local basis is in multiples of the tile width, centered at the tile.
namespace {
struct Chart {
    V coefficients;
    float merit;
    V color;
    float texture;
};
struct Relay {
    Brackets m;
    int tile,cols,rows,radius;
    float score;
    Chart* charts;
    float inv_length;
    __device__ int chart_index(int i,int j,int v)const{return (v*rows+j)*cols+i;}
    __device__ float at(Chart p,int i,int j,float x,float y)const{
        return p.coefficients.dot({1.f,x/tile-i-.5f,y/tile-j-.5f});
    }
};
__device__ float plane_sum(float x){
    #pragma unroll
    for(int i=16;i;i>>=1)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ unsigned hash_relay(unsigned x){
    x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;return x^(x>>16);
}
// 32 hypotheses per tile, from triples, pairs, a single local ray or
// frontoparallel depth. All are scored against the same observations.
__global__ void propose_charts(Relay r){
    __shared__ float4 obs[256]; // normalized (x,y), inverse depth, confidence
    __shared__ int ids[256],base[9];
    __shared__ float4 trial[32];
    int i=blockIdx.x,j=blockIdx.y,v=blockIdx.z,k=threadIdx.x;
    int lane=k&31,warp=k/32;
    int index=r.chart_index(i,j,v);
    Brackets m=r.m;
    int x=i*r.tile+((k%16)*2+1)*r.tile/32;
    int y=j*r.tile+((k/16)*2+1)*r.tile/32;
    int offset=m.index(min(x,m.w-1),min(y,m.h-1),v);
    float z=m.depth[offset];
    bool keep=x<m.w && y<m.h && z>m.near && z<m.far && m.weight[offset]>=m.min_mass;
    unsigned mask=__ballot_sync(0xffffffff,keep);
    if(!lane)base[warp]=__popc(mask);
    __syncthreads();
    if(!k){
        int n=0;
        #pragma unroll
        for(int t=0;t<8;++t){int c=base[t];base[t]=n;n+=c;}
        base[8]=n;
        r.charts[index]={};
    }
    __syncthreads();
    int n=base[8];
    if(n<12)return;
    if(keep){
        int p=base[warp]+__popc(mask&((1u<<lane)-1));
        obs[p]={float(x+.5f)/r.tile-i-.5f,float(y+.5f)/r.tile-j-.5f,1.f/z,fminf(1.f,m.weight[offset]*.65f)};
        ids[p]=k;
    }
    __syncthreads();
    Camera c=m.cams[v];
    float span=r.tile*m.step;
    float u=(i+.5f)*span,t=(j+.5f)*span;
    #pragma unroll 1
    for(int it=0;it<4;++it){
        int test=warp+8*it;
        unsigned seed=hash_relay(index*32u+test);
        float4 a=obs[seed%n];
        float4 b=obs[hash_relay(seed+1)%n];
        float4 d=obs[hash_relay(seed+2)%n];
        V slope{a.z,0,0};
        if(test<18){
            float dx=b.x-a.x,dy=b.y-a.y,du=d.x-a.x,dv=d.y-a.y;
            float det=dx*dv-dy*du;
            if(fabsf(det)>.045f){
                slope.y=((b.z-a.z)*dv-(d.z-a.z)*dy)/det;
                slope.z=(dx*(d.z-a.z)-du*(b.z-a.z))/det;
            }
        }else if(test<30){
            V ra=c.ray(u+a.x*span,t+a.y*span);
            V rb=c.ray(u+b.x*span,t+b.y*span);
            slope=chart_plane::slope(c,span,ra,rb,a.z,b.z,test<26);
        }
        slope.x-=a.x*slope.y+a.y*slope.z;
        float lo=fmaxf(.001f*r.inv_length,m.band*slope.x*slope.x);
        float w=0;
        if(slope.x>1.f/m.far && slope.x<1.f/m.near &&
           slope.y*slope.y+slope.z*slope.z<100.f*span*span*slope.x*slope.x/(c.fx*c.fx)){
            for(int p=lane;p<n;p+=32){
                float4 e=obs[p];
                float err=(e.z-slope.dot({1.f,e.x,e.y}))/lo;
                w+=e.w*fmaxf(0.f,1.f-err*err);
            }
        }
        float score=plane_sum(w);
        if(!lane)trial[test]={slope.x,slope.y,slope.z,score};
    }
    __syncthreads();
    if(warp)return;
    float4 best=trial[0];
    #pragma unroll
    for(int p=1;p<32;++p)if(trial[p].w>best.w)best=trial[p];
    if(best.w<fmaxf(9.f,n*.17f))return;
    V abc{best.x,best.y,best.z};
    V color{0,0,0};
    float var=0,quality=0;
    #pragma unroll 1
    for(int it=0;it<2;++it){
        float lo=fmaxf(.0005f*r.inv_length,m.band*abc.x*abc.x);
        float w=0,xx=0,xy=0,yy=0,ax=0,ay=0,bx=0,by=0,h=0;
        for(int p=lane;p<n;p+=32){
            float4 e=obs[p];
            float residual=e.z-abc.dot({1.f,e.x,e.y});
            float ratio=residual/lo;
            if(fabsf(ratio)>1.7f)continue;
            float mass=e.w/(1.f+2.f*ratio*ratio);
            w+=mass;ax+=mass*e.x;ay+=mass*e.y;
            xx+=mass*e.x*e.x;xy+=mass*e.x*e.y;yy+=mass*e.y*e.y;
            bx+=mass*residual*e.x;by+=mass*residual*e.y;h+=mass*residual;
            if(it){
                int q=ids[p];
                float a=(i*r.tile+((q%16)*2+1)*r.tile/32+.5f)*m.step;
                float b=(j*r.tile+((q/16)*2+1)*r.tile/32+.5f)*m.step;
                V sample=m.rgb(a,b,v);
                color=color+sample*mass;
                var+=mass*sample.norm2();
            }
        }
        w=plane_sum(w);xx=plane_sum(xx);xy=plane_sum(xy);yy=plane_sum(yy);
        ax=plane_sum(ax);ay=plane_sum(ay);bx=plane_sum(bx);by=plane_sum(by);h=plane_sum(h);
        if(w<8.f)return;
        float a=xx-ax*ax/w,b=xy-ax*ay/w,d=yy-ay*ay/w;
        float det=a*d-b*b;
        if(det<.00016f*w*w)return;
        float t1=bx-ax*h/w,t2=by-ay*h/w;
        float dx=(t1*d-t2*b)/det,dy=(t2*a-t1*b)/det;
        abc=abc+V{(h-ax*dx-ay*dy)/w,dx,dy};
        if(it){
            float spread=fminf(1.f,14.f*sqrtf(det)/w);
            quality=spread*w/n*fminf(1.f,w/48.f);
            color=V{plane_sum(color.x),plane_sum(color.y),plane_sum(color.z)}*(1.f/w);
            var=fmaxf(0.f,plane_sum(var)/w-color.norm2());
        }
    }
    if(!lane && quality>=r.score)r.charts[index]={abc,quality,color,var};
}
__device__ float corroborate(Relay r,V point,V color,int v,float z){
    Brackets m=r.m;
    float hit=0.f,conflict=0.f,photo=0.f;
    #pragma unroll 1
    for(int j=0;j<m.ncheck;++j){
        int src=m.sources[v*m.ncheck+j];
        Camera other=m.cams[src];
        V p=other.project(point);
        if(p.z<m.near || p.z>=m.far || p.x<0 || p.y<0 || p.x>=m.iw || p.y>=m.ih)continue;
        float x=p.x/m.step,y=p.y/m.step;
        int id=m.index(int(x),int(y),src);
        float depth=m.depth[id],band=2.f*m.band;
        if(depth>m.near && depth<p.z-band)continue;
        float diff=(color-m.rgb(p.x,p.y,src)).norm2()/(m.color*m.color);
        float angle=fminf(1.f,(other.center-m.cams[v].center).norm()/(z*.08f));
        float faith=angle/(1.f+diff*.35f);
        if(depth>m.near && m.weight[id]>.5f*m.min_mass){
            float e=(depth-p.z)/band;
            if(e>1.f)conflict+=fminf(1.f,e-1.f);
            else hit+=faith/(1.f+e*e);
        }else if(m.mode>1){
            int a=int(x)/r.tile,b=int(y)/r.tile;
            Chart c=r.charts[r.chart_index(a,b,src)];
            if(c.merit>0){
                float residual=(r.at(c,a,b,x,y)*p.z-1.f)*p.z/band;
                if(fabsf(residual)<1.5f)hit+=faith*.8f/(1.f+residual*residual);
                else if(residual< -1.5f && c.merit>.4f)conflict+=.5f;
            }
        }
        if(diff<9.f)photo+=faith;
    }
    return (hit+.32f*photo)/(1.f+conflict);
}
__global__ void propagate_charts(Relay r,float4* out){
    Brackets m=r.m;
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(i>=m.nx||j>=m.ny)return;
    int id=(v*m.ny+j)*m.nx+i;
    out[id]={};
    int x=min(i*m.stride+m.stride/2,m.w-1),y=min(j*m.stride+m.stride/2,m.h-1);
    float u=(x+.5f)*m.step,t=(y+.5f)*m.step;
    V color=m.rgb(u,t,v);
    int bx=x/r.tile,by=y/r.tile;
    V best{0,0,0};float merit=0;
    for(int a=max(0,bx-r.radius);a<=min(bx+r.radius,r.cols-1);++a)
        for(int b=max(0,by-r.radius);b<=min(by+r.radius,r.rows-1);++b){
            Chart c=r.charts[r.chart_index(a,b,v)];
            if(!c.merit)continue;
            float dx=(x+.5f)/r.tile-a-.5f,dy=(y+.5f)/r.tile-b-.5f;
            float diff=(color-c.color).norm2()/(m.color*m.color+fminf(4*m.color*m.color,c.texture));
            if(diff>12.f && m.mode!=3)continue;
            float q=c.merit/((1.f+.5f*(dx*dx+dy*dy))*(1.f+.35f*diff));
            if(q<=merit)continue;
            float val=r.at(c,a,b,x+.5f,y+.5f);
            if(val<1.f/m.far || val>1.f/m.near)continue;
            best={val,c.coefficients.y/r.tile,c.coefficients.z/r.tile};
            merit=q;
        }
    if(merit<r.score*.12f)return;
    Camera c=m.cams[v];
    float z=1.f/best.x;
    float support=corroborate(r,c.world(u,t,z),color,v,z);
    if(support<m.views)return;
    float weight=m.gain*fminf(1.5f,support/m.views)*fminf(1.f,.3f+merit*3.f);
    out[id]={best.x,best.y,best.z,weight};
}
}
void relay(const Scene& s,Data& data,Depth& d,const Options& o,Record& rec){
    Timer t;
    int stride=std::max(1,o.relay_step/d.step),nx=ceildiv(d.w,stride),ny=ceildiv(d.h,stride);
    int tile=std::max(1,o.relay_tile/d.step),cols=ceildiv(d.w,tile),rows=ceildiv(d.h,tile);
    Brackets m{d.values(),d.weights(),data.cams.p,data.rgb.p,data.sources.p,d.w,d.h,s.w,s.h,
        data.cw(),data.ch(),data.rgb_step,d.step,o.ncheck,stride,nx,ny,{},
        o.relay,0,0,o.zmin,o.zmax,o.relay_color,o.relay_mass,o.pitch*o.relay_band,o.relay_weight,o.relay_views};
    Gpu<Chart> charts(size_t(cols)*rows*s.n());
    Gpu<float4> candidates(size_t(nx)*ny*s.n());
    Relay r{m,tile,cols,rows,o.relay_span,o.relay_min,charts.p,1.f/o.length_unit};
    dim3 threads(16,8);
    propose_charts<<<dim3(cols,rows,s.n()),256>>>(r);
    propagate_charts<<<dim3(ceildiv(nx,16),ceildiv(ny,8),s.n()),threads>>>(r,candidates.p);
    apply_proposals<<<dim3(ceildiv(d.w,16),ceildiv(d.h,8),s.n()),threads>>>(m,candidates.p,d.z.p,d.conf.p);
    rec.stage("relay",t);
}
