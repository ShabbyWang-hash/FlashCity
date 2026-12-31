// Low-resolution signed-distance estimates over the same active bricks.
// Each parent records a measured centroid, mean tangent, color and mass.
// Coarse estimates reach across small holes in the fine field. They are
// extrapolated to a fine site from both sides and screened by variance,
// orientation and tangential balance before any value is written.
namespace patches {
struct alignas(16) Parent { V p;float w; V n;uchar4 rgb; };
struct alignas(16) Model { V n;float d;V rgb;float w; };
__device__ inline int parent(Grid g,int k,int b,int x,int y,int z){
    if(unsigned(x|y|z)>=2u){
        b=g.index[k+(x>>1)+(y>>1)*g.nx+(z>>1)*g.nx*g.ny];
        if(b<0)return -1;
    }
    return b*8+(x&1)+((y&1)<<1)+((z&1)<<2);
}
__device__ float reduce_warp(float a){
    #pragma unroll
    for(int s=16;s>0;s/=2)a+=__shfl_down_sync(0xffffffff,a,s);
    return a;
}
__device__ V reduce_warp(V a){return {reduce_warp(a.x),reduce_warp(a.y),reduce_warp(a.z)};}
__global__ void down(Address a,const Sample* s,const Plane* planes,Parent* coarse,MomentOptions o){
    int c=blockIdx.x*8+(threadIdx.x>>5),lane=threadIdx.x&31;
    int bx=(c&1)*4,by=(c&2)*2,bz=c&4;
    float w=0;
    V pos{},normal{},color{};
    #pragma unroll
    for(int t=lane;t<64;t+=32){
        int x=t&3,y=(t>>2)&3,z=t>>4;
        int at=blockIdx.x*BS+local(x+bx,y+by,z+bz);
        int j=a.at(at);if(j<0)continue;
        Plane f=planes[j];Sample p=s[j];
        float m=f.quality;
        float q=fmaxf(0.f,o.recover*p.weight-m);
        V d=V{float(x-1),float(y-1),float(z-1)}+p.p;
        float mass=m+q;
        w+=mass;
        pos=pos+d*mass+f.n*(m*f.delta);
        normal=normal+f.n*m+p.eye*q;
        color=color+unpack(p.rgb)*mass;
    }
    w=reduce_warp(w);pos=reduce_warp(pos);normal=reduce_warp(normal);color=reduce_warp(color);
    if(!lane){
        float inv=1.f/fmaxf(.0001f,w);
        coarse[c]={pos*inv,w,normal*inv,pack(color*inv)};
    }
}
#include "structures.inc"
__global__ void approximate(Grid g,const Parent* coarse,Model* models,MomentOptions o,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int b=i>>3,k=g.keys[b];
    int ix=i&1,iy=(i>>1)&1,iz=(i>>2)&1;
    float r2=sq(o.radius2),ir2=1.f/r2;
    float w=0,signed_sum=0,square=0;
    V displacement{},normal{},color{};
    int r=o.pyramid;
    #pragma unroll 1
    for(int z=-r;z<=r;++z)for(int y=-r;y<=r;++y)for(int x=-r;x<=r;++x){
        int peer=parent(g,k,b,ix+x,iy+y,iz+z);
        if(peer<0)continue;
        Parent v=coarse[peer];if(v.w<=.001f)continue;
        V d=V{float(4*x),float(4*y),float(4*z)}+v.p;
        float d2=d.norm2();
        if(d2>=r2)continue;
        float mass=fminf(v.w,18.f)*sq(1.f-d2*ir2);
        float height=-v.n.dot(d);
        w+=mass;signed_sum+=height*mass;square+=height*height*mass;
        normal=normal+v.n*mass;displacement=displacement+d*mass;
        color=color+unpack(v.rgb)*mass;
    }
    float inv=1.f/fmaxf(.0001f,w);
    V n=normal*inv;
    float coherence=n.norm2();
    V axis=n.unit();
    V delta=displacement*inv;
    float tangent=fmaxf(0.f,delta.norm2()-sq(delta.dot(axis)));
    float height=signed_sum*inv;
    float variance=fmaxf(0.f,square*inv-height*height);
    float margin=sat((coherence-sq(o.reliable))*2.35f);
    float balance=1.f/(1.f+sq(tangent/sq(o.span2))+sq(variance/sq(o.band2)));
    float weight=margin*balance*sat(w/o.mass2);
    float shift=height*rsqrtf(fmaxf(.35f,coherence));
    models[i]={axis,shift,color*inv,weight};
}
// Full camera checks are optional. Evaluate free space only where the
// projected tangent has positive orientation and a valid depth exists.
__global__ void verify(Grid g,Maps m,Model* models,MomentOptions o,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Model a=models[i];
    if(a.w<.001f)return;
    V c=g.pos(g.coord(g.keys[i>>3]),0)+V{float((i&1)*4)+1.5f,float((i&2)*2)+1.5f,float(i&4)+1.5f}*g.dx;
    V p=c-a.n*(a.d*g.dx);
    float support=0,against=0;
    for(int v=0;v<m.n;++v){
        Camera view=m.cams[v];V q=view.project(p);
        if(q.z<m.zmin||q.z>m.zmax||q.x<0||q.y<0||q.x>=m.iw||q.y>=m.ih)continue;
        V u=view.center-p;
        float cot=u.dot(a.n)*rsqrtf(u.norm2());
        if(cot<.13f)continue;
        int j=(v*m.h+int(q.y/m.step))*m.w+int(q.x/m.step);
        float z=m.z[j];
        if(!(z>m.zmin&&z<m.zmax))continue;
        float d=(z-q.z)*cot/(g.dx*2.6f);
        float w=cot*sat(m.conf[j]*.8f);
        support+=w/(1.f+d*d);
        against+=w*sat(d-1.f);
    }
    models[i].w*=(.75f+support)/(.75f+support+o.carve*against);
}
// The coarse and fine estimates depend on many of the same rays. Use
// the stronger of the two scores instead of summing their confidences.
// Opposed zero crossings reduce the influence of the coarse plane.
__device__ inline int credit(float weight,float disagreement,MomentOptions o){
    float precision=sqrtf(weight/o.cut2);
    float gate=1.f/(1.f+sq(disagreement/o.band2));
    return max(1,min(255,rnd(32.f*o.contour_parent*gate*precision)));
}
__global__ void up(Grid g,const Model* fine,MomentOptions o){
    __shared__ Model cache[64];
    int b=blockIdx.x,i=threadIdx.x,k=g.keys[b],at=b*BS+i;
    if(i<64){
        int j=parent(g,k,b,(i&3)-1,((i>>2)&3)-1,(i>>4)-1);
        cache[i]=j<0?Model{}:fine[j];
    }
    __syncthreads();
    Cell v=g.cells[at];
    if(v.tsdf!=missing&&o.crossfade==0&&!o.contour_parent)return;
    int x=i&7,y=(i>>3)&7,z=i>>6;
    int u=(x+2)>>2,t=(y+2)>>2,r=(z+2)>>2;
    V local{float(x+2-4*u)+.5f,float(y+2-4*t)+.5f,float(z+2-4*r)+.5f};
    float w=0,h=0,s=0;
    V norm{},rgb{};
    #pragma unroll
    for(int c=0;c<8;++c){
        int dx=c&1,dy=(c>>1)&1,dz=c>>2;
        Model a=cache[u+dx+4*(t+dy)+16*(r+dz)];
        if(a.w<.0001f)continue;
        V d=local-V{float(dx*4),float(dy*4),float(dz*4)};
        float wt=(4-abs(d.x))*(4-abs(d.y))*(4-abs(d.z))*(a.w*(1.f/64));
        float y0=a.d+a.n.dot(d);
        w+=wt;h+=wt*y0;s+=wt*y0*y0;
        norm=norm+a.n*wt;rgb=rgb+a.rgb*wt;
    }
    if(w<o.cut2)return;
    float iw=1.f/w;
    float mean=h*iw,var=fmaxf(0.f,s*iw-mean*mean);
    float weight=w*sat((norm.norm2()*iw*iw-.21f)*1.75f)/(1.f+sq(var/sq(o.band2)));
    float trust=plane_disagreement::trust(mean,s*iw,norm*iw,o.form_radius,o.form_noise);
    weight*=1.f-o.form_protect*(1.f-trust);
    if(weight<o.cut2||fabsf(mean)>3.25f)return;
    if(v.tsdf!=missing){
        float delta=mean-v.tsdf/g.dx;
        float blend=trust*o.crossfade*sat(2.f*weight)/((1.f+.025f*v.rgb.w)*(1.f+sq(delta/o.band2)));
        if(o.contour_parent){
            int support=credit(weight,delta,o);
            float fraction=float(support)/(support+v.rgb.w);
            blend+=o.contour_tie*fraction*(1.f-blend)/(1.f+sq(1.5f*delta/o.band2));
            v.rgb.w=max(int(v.rgb.w),support);
        }
        v.tsdf+=g.dx*blend*delta;
    }else{
        v.tsdf=mean*g.dx;v.rgb=pack(rgb*iw);
        v.rgb.w=o.contour_parent?credit(weight,0.f,o):0;
    }
    g.cells[at]=v;
}
void prepare(Grid g,Maps m,int n,Address addr,const Sample* s,const Plane* p,Gpu<Model>& result,MomentOptions o,Record& rec,Timer& t){
    Gpu<Parent> coarse(size_t(n)*8);result.resize(coarse.n);
    down<<<n,256>>>(addr,s,p,coarse.p,o);
    if(o.structure)structural<<<ceildiv(8*n,128),128>>>(g,coarse.p,result.p,o,8*n);
    else approximate<<<ceildiv(8*n,128),128>>>(g,coarse.p,result.p,o,8*n);
    sync_gpu();rec.stage("patch_multiscale",t);
    if(o.carve>0){
        verify<<<ceildiv(8*n,128),128>>>(g,m,result.p,o,8*n);
        sync_gpu();rec.stage("patch_visibility",t);
    }
}
}
