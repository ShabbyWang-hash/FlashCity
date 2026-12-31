// Solve a screened indicator field. The oriented measurements prescribe
// normal flux, a sparse zero set and a separate support solve. Empty space
// gets independent positive constraints from cameras. Hull interiors have
// their own (much weaker) prior, used only in explicit foreground mode.
namespace flux {
struct Source {float target,diagonal,confidence,normalizer;};
struct Cue {float outside,inside;};
__device__ inline int adjacent(Grid g,int b,int j,int axis,int step){
    int x=j&7,y=(j>>3)&7,z=j>>6;
    return neighbour(g,g.keys[b],b,x+(axis==0?step:0),y+(axis==1?step:0),z+(axis==2?step:0));
}
__global__ void enlarge(Grid g,int* active,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int3 u=g.coord(i);
    if(!u.x||!u.y||!u.z||u.x>=g.nx-1||u.y>=g.ny-1||u.z>=g.nz-1)return;
    int off=g.nx*g.ny;
    active[i]=(g.index[i]>=0||g.index[i-1]>=0||g.index[i+1]>=0||g.index[i-g.nx]>=0||
               g.index[i+g.nx]>=0||g.index[i-off]>=0||g.index[i+off]>=0);
}
__global__ void copy(Grid g,Grid next){
    int b=blockIdx.x,i=threadIdx.x,old=g.index[next.keys[b]];
    next.cells[b*BS+i]=old<0?Cell{missing,make_uchar4(0,0,0,0)}:g.cells[old*BS+i];
}
// Each 2^3 group queries all views at the group center. A nearer surface
// occludes the point. A distant measurement exposes free space. Use an
// inside vote only for object fields with a supplied foreground.
__global__ void sight(Grid g,Maps m,const unsigned char* alpha,Cue* out,MomentOptions o){
    int j=threadIdx.x,b=blockIdx.x;
    int x=(j&3)*2,y=((j>>2)&3)*2,z=(j>>4)*2;
    V p=g.pos(g.coord(g.keys[b]),local(x,y,z))+V{.5f,.5f,.5f}*g.dx;
    float empty=0,seen=0,free=0,close=0,behind=0;
    for(int k=0;k<m.n;++k){
        Camera c=m.cams[k];V q=c.project(p);
        if(!rim::inside(q,m))continue;
        seen+=1;
        if(alpha&&alpha[(k*m.ih+int(q.y))*m.iw+int(q.x)]<128){empty+=1;continue;}
        int v=(k*m.h+min(m.h-1,int(q.y/m.step)))*m.w+min(m.w-1,int(q.x/m.step));
        float z=m.z[v];
        if(z<=m.zmin||z>=m.zmax)continue;
        float w=sat(m.conf[v]*.85f);
        float e=(z-q.z)/g.dx;
        float margin=o.flux_band;
        free+=w*sat((e-margin)/margin);
        behind+=w*sat((-e-margin)/margin);
        close+=w/(1.f+sq(e/margin));
    }
    float occ=sat((free-.65f)/(.9f+1.8f*close)),inside=0;
    if(alpha){
        occ=fmaxf(occ,sat((empty-.9f)/1.4f));
        if(seen>m.n*.35f){
            inside=(1.f-occ)*sat((behind-1.f)/4.f)/(1.f+sq(close)+2.f*empty+2.f*free);
        }
    }
    out[b*64+j]={occ*o.flux_air,inside*o.flux_inner};
}
__device__ inline float trust(Cell c,MomentOptions o){
    if(c.tsdf==missing)return 0.f;
    return c.rgb.w?o.flux_base+(1.f-o.flux_base)*sat(c.rgb.w/40.f):o.flux_soft;
}
__global__ void gradient(Grid g,float4* out,uchar4* coarse,MomentOptions o){
    int j=threadIdx.x,b=blockIdx.x,i=b*BS+j;
    Cell q=g.cells[i];
    float w=trust(q,o);
    V n{};
    if(w>0){
        float axis[3];
        #pragma unroll
        for(int k=0;k<3;++k){
            int l=adjacent(g,b,j,k,-1),r=adjacent(g,b,j,k,1);
            float a=l<0?missing:g.cells[l].tsdf,c=r<0?missing:g.cells[r].tsdf;
            int count=(a!=missing)+(c!=missing);
            axis[k]=((c==missing?q.tsdf:c)-(a==missing?q.tsdf:a))/(max(1,count)*g.dx);
        }
        n={axis[0],axis[1],axis[2]};
        float v=q.tsdf/(g.dx*o.flux_width);
        float a=w/(1.f+sq(v*v)) * rsqrtf(fmaxf(.45f,n.norm2()));
        n=n*a;
    }
    out[i]=make_float4(n.x,n.y,n.z,w);
    V c=patches::reduce_warp(unpack(q.rgb)*w);
    w=patches::reduce_warp(w);
    __shared__ float4 temp[16];
    if(!(j&31))temp[j>>5]=make_float4(c.x,c.y,c.z,w);
    __syncthreads();
    if(!j){
        V color{};float sum=0;
        #pragma unroll
        for(int u=0;u<16;++u){float4 t=temp[u];color=color+V{t.x,t.y,t.z};sum+=t.w;}
        uchar4 p=pack(color*(1.f/fmaxf(1.f,sum)));
        p.w=byte(sum);
        coarse[b]=p;
    }
}
__global__ void filter(Grid g,const float4* src,float4* dst,int k){
    int b=blockIdx.x,j=threadIdx.x,i=b*BS+j;
    int a=adjacent(g,b,j,k,-1),c=adjacent(g,b,j,k,1);
    float4 u=src[i],v=a<0?float4{}:src[a],w=c<0?float4{}:src[c];
    dst[i]=make_float4((v.x+w.x+2*u.x)*.25f,(v.y+w.y+2*u.y)*.25f,
                       (v.z+w.z+2*u.z)*.25f,(v.w+w.w+2*u.w)*.25f);
}
__device__ inline float component(float4 v,int k){return k==0?v.x:k==1?v.y:v.z;}
__global__ void constraint(Grid g,const float4* norm,const Cue* hints,Source* rhs,float2* state,MomentOptions o){
    int b=blockIdx.x,j=threadIdx.x,i=b*BS+j;
    int degree=0;
    float dive=0;
    #pragma unroll
    for(int k=0;k<3;++k)for(int side=-1;side<=1;side+=2){
        int peer=adjacent(g,b,j,k,side);
        if(peer<0)continue;
        // One edge appears with opposite signs in the two normal equations.
        float4 a=norm[i],c=norm[peer];
        dive-=side*.5f*(component(a,k)+component(c,k));
        ++degree;
    }
    Cell q=g.cells[i];
    float mass=trust(q,o);
    float d=mass>0?harmonic::limited(q.tsdf/g.dx,o.flux_width):0;
    float pin=o.flux_pin*mass/(1.f+sq(.66f*d));
    float anchor=mass*1.5f;
    float pressure=0,reference=0;
    if(hints){
        int id=((j&7)>>1)|(((j>>4)&3)<<2)|(((j>>7)&3)<<4);
        Cue h=hints[b*64+id];
        float weight=1.f-.98f*mass;
        pressure=(h.outside+h.inside)*weight;
        reference=(h.outside-h.inside)*weight*o.flux_width;
    }
    float source=d*pin+o.flux_gain*dive+reference;
    rhs[i]={source,1.f/(degree+pin+pressure+.0001f),anchor,1.f/(degree+anchor+o.flux_leak)};
    state[i]={d*mass+reference,fmaxf(mass,norm[i].w)};
}
// Red/black at the *global lattice* scale. Each face-neighbour belongs to
// the opposite color, including across bricks. Every phase is race free.
__global__ void relax(Grid g,const Source* rhs,float2* field,int odd,float omega){
    int b=blockIdx.x,l=threadIdx.x;
    int y=(l>>2)&7,z=(l>>5),x=(l&3)*2+((y+z+odd)&1);
    int j=local(x,y,z),i=b*BS+j;
    Source a=rhs[i];
    float d=a.target,w=a.confidence;
    #pragma unroll
    for(int k=0;k<3;++k)for(int s=-1;s<=1;s+=2){
        int peer=adjacent(g,b,j,k,s);
        if(peer<0)continue;
        float2 u=field[peer];d+=u.x;w+=u.y;
    }
    float2 q=field[i];
    field[i]={q.x+omega*(d*a.diagonal-q.x),q.y+omega*(w*a.normalizer-q.y)};
}
#include "levelset.inc"
__global__ void finish(Grid g,const float2* field,const uchar4* colors,MomentOptions o){
    int b=blockIdx.x,j=threadIdx.x,i=b*BS+j;
    Cell c=g.cells[i];float2 value=field[i];bool observed=c.tsdf!=missing&&c.rgb.w!=0;
    if(value.y<(observed?o.flux_erode:o.flux_support)){
        g.cells[i]={missing,make_uchar4(0,0,0,0)};return;
    }
    float dist=harmonic::limited(value.x,o.flux_width*2)*g.dx;
    if(observed)dist+=(c.tsdf-dist)*o.flux_retain;
    if(c.tsdf==missing){
        int x=j&7,y=(j>>3)&7,z=j>>6;
        int k=g.keys[b];
        V color{};float sum=0;
        for(int t=0;t<8;++t){
            int xx=t&1?(x<4?-1:1):0,yy=t&2?(y<4?-1:1):0,zz=t&4?(z<4?-1:1):0;
            int id=g.index[k+xx+g.nx*(yy+g.ny*zz)];if(id<0)continue;
            uchar4 p=colors[id];
            float w=p.w/(2.f+sq(x-3.5f-8*xx)+sq(y-3.5f-8*yy)+sq(z-3.5f-8*zz));
            color=color+unpack(p)*w;sum+=w;
        }
        c.rgb=pack(sum>0?color*(1.f/sum):V{127,127,127});c.rgb.w=0;
    }
    c.tsdf=dist;
    g.cells[i]=c;
}
void apply(Grid& g,Maps m,int& blocks,Gpu<int>& index,Gpu<int>& keys,Gpu<Cell>& cells,Data& data,
           MomentOptions o,Record& rec,Timer& t){
    require(blocks<350000,"Flux field is for bounded volumes. Use local continuation on larger scenes.");
    for(int j=0;j<o.flux_grow;++j){
        Grid next=g;
        Gpu<int> active(g.count()+1),newkeys;active.zero();next.index=active.p;
        enlarge<<<ceildiv(g.count(),256),256>>>(g,active.p,g.count());
        int nb=compact_blocks(next,active,newkeys);
        require(nb<350000,"Expand fewer bricks in the flux field");
        Gpu<Cell> result(size_t(nb)*BS);next.cells=result.p;
        copy<<<nb,BS>>>(g,next);
        caps::replace(index,active);caps::replace(keys,newkeys);caps::replace(cells,result);
        blocks=nb;g=next;
    }
    rec.metric("flux_blocks",blocks);
    Gpu<Cue> free;
    if(o.flux_air||o.flux_inner){
        free.resize(size_t(blocks)*64);
        sight<<<blocks,64>>>(g,m,data.alpha.p,free.p,o);
    }
    Gpu<uchar4> colors(blocks);
    Gpu<float2> field(cells.n);
    Gpu<Source> rhs(cells.n);
    {
        Gpu<float4> grad(cells.n),tmp(o.flux_filter?cells.n:0);
        gradient<<<blocks,BS>>>(g,grad.p,colors.p,o);
        for(int j=0;j<o.flux_filter;++j)for(int k=0;k<3;++k){
            filter<<<blocks,BS>>>(g,grad.p,tmp.p,k);
            std::swap(grad.p,tmp.p);
        }
        constraint<<<blocks,BS>>>(g,grad.p,free.p,rhs.p,field.p,o);
    }
    free.clear();rec.stage("oriented_flux",t);
    for(int pass=0;pass<o.flux;++pass)
        for(int parity=0;parity<2;++parity)
            relax<<<blocks,256>>>(g,rhs.p,field.p,parity,o.flux_sor);
    if(o.levelset)bounded<<<blocks,BS>>>(g,m,data.alpha.p,field.p,o);
    else finish<<<blocks,BS>>>(g,field.p,colors.p,o);
    sync_gpu();rec.stage("screened_field",t);
}
}
