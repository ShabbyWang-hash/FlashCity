// Dense support for planar or gently curved material. Fit local planes
// directly on the trusted inverse-depth samples. A tile can borrow a plane
// from compatible surrounding tiles only if other cameras support it.
// Each stage is read-only on the previous one. A synthesized depth cannot
// take part in deciding whether a neighboring hole is real.
namespace tiles {
struct Plane {
    float z,dx,dy,quality;
    __device__ float at(float x,float y)const{return z+dx*x+dy*y;}
    __device__ Plane shift(float x,float y)const{return {at(x,y),dx,dy,quality};}
};
struct Input {
    int w,h,step,iw,ih,sw,sh,cs;
    int nx,ny,tile,ncheck,views;
    float min_z,max_z,tol,slope,weight,smooth,need,photometric,negative,positive;
    int radius,seeds;
    const Camera* c;
    const int* sources;
    const unsigned char* rgb;
    Channel<false> depth;
    Channel<true> conf;
    __device__ bool valid(int x,int y)const{return unsigned(x)<nx && unsigned(y)<ny;}
    __device__ int id(int j,int x,int y)const{return (j*ny+y)*nx+x;}
    __device__ V color(int j,float x,float y)const{
        int u=max(0,min(sw-1,int(x/cs))),v=max(0,min(sh-1,int(y/cs)));
        auto f=rgb+3*(size_t(j)*sw*sh+v*sw+u);
        return {float(f[0]),float(f[1]),float(f[2])};
    }
};
__device__ __forceinline__ float total(float v){
    #pragma unroll
    for(int d=16;d;d>>=1)v+=__shfl_xor_sync(0xffffffff,v,d);
    return v;
}
__device__ __forceinline__ V get(V xyz,int i){
    return {__shfl_sync(0xffffffff,xyz.x,i),__shfl_sync(0xffffffff,xyz.y,i),
            __shfl_sync(0xffffffff,xyz.z,i)};
}
__device__ Plane solve(Plane p,V pt,float weight,float tol){
    float e=(pt.z-p.at(pt.x,pt.y))/(tol*p.z);
    float a=weight/(1.f+e*e);
    float m=total(a),x=total(a*pt.x),y=total(a*pt.y),z=total(a*pt.z);
    float r=1.f/fmaxf(m,1.e-5f);
    float xx=total(a*pt.x*pt.x)-x*x*r,yy=total(a*pt.y*pt.y)-y*y*r;
    float xy=total(a*pt.x*pt.y)-x*y*r;
    float xz=total(a*pt.x*pt.z)-x*z*r,yz=total(a*pt.y*pt.z)-y*z*r;
    float det=xx*yy-xy*xy;
    if(m<.5f || det<.0045f*m*m)return {p.z,0,0,0};
    float dx=(xz*yy-yz*xy)/det,dy=(yz*xx-xz*xy)/det;
    return {(z-dx*x-dy*y)*r,dx,dy,m};
}
__global__ void fit(Input a,int count,Plane* planes){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=count)return;
    int k=threadIdx.x%32;
    int v=id/(a.nx*a.ny),tx=id%a.nx,ty=(id/a.nx)%a.ny;
    float cx=(tx+.5f)*a.tile,cy=(ty+.5f)*a.tile;
    float u=((k&7)-3.5f)*.22f;
    float t=((k>>3)-1.5f)*.415f+(k&1?.092f:-.092f);
    int x=__float2int_rd(cx+u*a.tile),y=__float2int_rd(cy+t*a.tile);
    int idx=(v*a.h+y)*a.w+x;
    bool in=unsigned(x)<a.w && unsigned(y)<a.h;
    float z=in?a.depth[idx]:0.f;
    bool valid=z>a.min_z && z<a.max_z;
    float conf=valid?(a.conf?fminf(1.f,a.conf[idx]):1.f):0.f;
    unsigned used=__ballot_sync(0xffffffff,valid);
    if(__popc(used)<a.seeds)return;
    V pt{(x+.5f-cx)/a.tile,(y+.5f-cy)/a.tile,valid?1.f/z:0.f};
    float scale=a.tile*a.step/a.c[v].fx,limit=scale*a.slope;
    // Generate triples only from nonempty strata. Rare narrow baselines
    // are rejected again by the covariance determinant in solve().
    Plane best{};
    #pragma unroll 1
    for(int i=0;i<10;i++){
        int ix=(id+7*i)&31,iy=(ix+11+3*i)&31,iz=(ix+26-2*i)&31;
        unsigned m=used&(~0u<<ix);ix=__ffs(m?m:used)-1;
        m=used&(~0u<<iy);iy=__ffs(m?m:used)-1;
        m=used&(~0u<<iz);iz=__ffs(m?m:used)-1;
        V p=get(pt,ix),b=get(pt,iy)-p,c=get(pt,iz)-p;
        V n=b.cross(c);
        float dx=0,dy=0;
        if(fabsf(n.z)>.10f){dx=-n.x/n.z;dy=-n.y/n.z;}
        Plane q{p.z-dx*p.x-dy*p.y,dx,dy,0.f};
        if(q.z<=0 || dx*dx+dy*dy>limit*limit*q.z*q.z)continue;
        float d=(pt.z-q.at(pt.x,pt.y))/(a.tol*q.z);
        q.quality=total(conf/(1.f+d*d));
        if(q.quality>best.quality)best=q;
    }
    if(best.quality<.39f*a.seeds)return;
    best=solve(best,pt,conf,1.35f*a.tol);
    best=solve(best,pt,conf,.85f*a.tol);
    if(!(best.quality>.47f*a.seeds && best.z>1.f/a.max_z && best.z<1.f/a.min_z &&
         best.dx*best.dx+best.dy*best.dy<limit*limit*best.z*best.z))return;
    best.quality=fminf(1.f,best.quality/(.5f*__popc(used)+5.f));
    if(!k)planes[id]=best;
}
__device__ float agree(Plane p,Plane q,float tol){
    if(!q.quality || q.z<=0)return 0.f;
    float d=(q.z-p.z)/(p.z*tol),x=(q.dx-p.dx)/(p.z*tol),y=(q.dy-p.dy)/(p.z*tol);
    return 1.f/(1.f+d*d+.16f*(x*x+y*y));
}
__global__ void predict(Input a,int count,const Plane* anchors,Plane* output){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    int v=id/(a.nx*a.ny),tx=id%a.nx,ty=(id/a.nx)%a.ny;
    Plane best=anchors[id];
    if(best.quality==0 && a.radius){
        float merit=0.f;
        for(int j=0;j<4;j++){
            int u=j==0?0:1,w=j==1?0:(j==3?-1:1);
            Plane p{},q{};int l=0,r=0;
            for(int b=1;b<=a.radius;b++){
                if(!l && a.valid(tx-b*u,ty-b*w)){
                    p=anchors[a.id(v,tx-b*u,ty-b*w)].shift(b*u,b*w);
                    if(p.quality>0)l=b;
                }
                if(!r && a.valid(tx+b*u,ty+b*w)){
                    q=anchors[a.id(v,tx+b*u,ty+b*w)].shift(-b*u,-b*w);
                    if(q.quality>0)r=b;
                }
                if(l && r)break;
            }
            if(!l||!r||!(p.z>0 && q.z>0))continue;
            float s=fminf(p.quality,q.quality)*agree(p,q,a.tol*(l+r))/(1.f+.08f*(l+r));
            if(s>merit && s>.12f){
                merit=s;
                float f=float(l)/(l+r);
                best={p.z+(q.z-p.z)*f,p.dx+(q.dx-p.dx)*f,p.dy+(q.dy-p.dy)*f,s};
            }
        }
    }
    if(!(best.quality>0 && best.z>1.f/a.max_z && best.z<1.f/a.min_z))return;
    float weight=0.f;
    Plane sum{};
    #pragma unroll
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        if(!a.valid(tx+i,ty+j))continue;
        Plane q=anchors[a.id(v,tx+i,ty+j)].shift(-i,-j);
        float k=agree(best,q,2.25f*a.tol)*q.quality;
        if(k<.055f)continue;
        if(i==0&&j==0)k*=2;
        weight+=k;
        sum.z+=k*q.z;sum.dx+=k*q.dx;sum.dy+=k*q.dy;
    }
    if(weight<a.need && anchors[id].quality>0)return;
    if(weight>.001f){
        float f=.47f;
        best.z+=f*(sum.z/weight-best.z);
        best.dx+=f*(sum.dx/weight-best.dx);
        best.dy+=f*(sum.dy/weight-best.dy);
    }
    // Reproject the center onto untouched stereo and plane observations
    // from peers. Do not penalize a ray blocked by a measured foreground.
    Camera ref=a.c[v];
    float u=(tx+.5f)*a.tile*a.step,t=(ty+.5f)*a.tile*a.step;
    if(u>=a.iw || t>=a.ih)return;
    V rgb=a.color(v,u,t);
    V point=ref.world(u,t,1.f/best.z);
    float pos=0.f,neg=0.f;
    for(int k=0;k<a.views;k++){
        int s=a.sources[v*a.ncheck+k];
        V q=a.c[s].project(point);
        if(!(q.z>a.min_z && q.z<a.max_z && q.x>=0 && q.y>=0 && q.x<a.iw && q.y<a.ih))continue;
        float px=q.x/a.step,py=q.y/a.step;
        float z=a.depth[(s*a.h+int(py))*a.w+int(px)];
        float w=1.f;
        if(!(z>a.min_z && z<a.max_z)){
            px/=a.tile;py/=a.tile;
            Plane p=anchors[a.id(s,int(px),int(py))];
            if(p.quality<=0)continue;
            z=1.f/p.at(px-int(px)-.5f,py-int(py)-.5f);
            w=p.quality;
        }
        float e=(z/q.z-1.f)/(1.8f*a.tol);
        if(e< -2.5f)continue;
        if(e>1.5f)neg+=w*fminf(1.f,e-1.5f);
        float c=1.f;
        if(a.photometric>0){
            V diff=a.color(s,q.x,q.y)-rgb;
            c=1.f/(1.f+diff.norm2()/(3*a.photometric*a.photometric));
        }
        pos+=w*c/(1.f+.65f*e*e);
    }
    if(pos<a.positive || neg>a.negative+.48f*pos)return;
    best.quality=fminf(1.3f,(.54f+.46f*best.quality)*(.65f+.65f*pos/(pos+2.f*neg+.5f)));
    output[id]=best;
}
__global__ void apply(Input a,int count,const Plane* grid,float* raw,float* conf){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    float prev=a.depth[id];
    if(prev>0 && !a.smooth)return;
    int x=id%a.w,y=(id/a.w)%a.h,v=id/(a.w*a.h);
    float u=(x+.5f)/a.tile,t=(y+.5f)/a.tile;
    int cx=int(u),cy=int(t);
    Plane center=grid[a.id(v,cx,cy)];
    if(!center.quality)return;
    Plane p=center.shift(u-cx-.5f,t-cy-.5f);
    float w=1.f,sum=p.z;
    int x1=cx+(u-cx>.5f?1:-1),y1=cy+(t-cy>.5f?1:-1);
    #pragma unroll
    for(int k=1;k<=3;k++){
        int i=(k&1)?x1:cx,j=(k&2)?y1:cy;
        if(!a.valid(i,j))continue;
        Plane q=grid[a.id(v,i,j)].shift(u-i-.5f,t-j-.5f);
        if(q.quality<=0)continue;
        float delta=(q.z-p.z)/(a.tol*p.z);
        float r=(1.f-fabsf(u-i-.5f))*(1.f-fabsf(t-j-.5f))/(1.f+delta*delta);
        w+=r;sum+=r*q.z;
    }
    if(!(sum>0))return;
    float z=w/sum;
    if(!(z>a.min_z && z<a.max_z))return;
    float mass=a.weight*center.quality;
    if(prev>0){
        float e=(z/prev-1.f)/a.tol;
        z=prev+(z-prev)*a.smooth*center.quality/(1.f+e*e);
        mass=a.conf?a.conf[id]:1.f;
    }
    if(conf){raw[id]=z;conf[id]=mass;}
    else raw[id]=__uint_as_float(((__float_as_uint(z)+128u)&~255u)|
                                      unsigned(min(255,max(1,__float2int_rn(40.f*mass)))));
}
}
void tile_planes(Data& data,Depth& d,const Options& o,Record& rec){
    using namespace tiles;
    Timer t;
    int nx=ceildiv(d.w,o.sheet_tile),ny=ceildiv(d.h,o.sheet_tile);
    Input a{d.w,d.h,d.step,data.w,data.h,data.cw(),data.ch(),data.rgb_step,nx,ny,o.sheet_tile,o.ncheck,
        std::min(o.ncheck,o.sheet_views),o.zmin,o.zmax,o.sheet_tol,o.sheet_slope,o.sheet_weight,o.sheet_smooth,
        o.sheet_need,o.sheet_rgb,o.sheet_veto,o.sheet_hits,o.sheet_gap,o.sheet_seeds,data.cams.p,data.sources.p,
        data.rgb.p,d.values(),d.weights()};
    require(d.n==data.n && (d.packed||d.conf.p) && data.rgb.p,"Tile model needs stereo and photos");
    int count=nx*ny*d.n;
    Gpu<Plane> a1(count),a2(count);a1.zero();a2.zero();
    fit<<<ceildiv(count,4),128>>>(a,count,a1.p);
    predict<<<ceildiv(count,128),128>>>(a,count,a1.p,a2.p);
    apply<<<ceildiv(d.z.n,256),256>>>(a,d.z.n,a2.p,d.z.p,d.packed?nullptr:d.conf.p);
    rec.stage("sheet_planes",t);
}
