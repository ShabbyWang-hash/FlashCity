// Direct fusion of the accepted PatchMatch intersections. Unit of local
// coordinates is one voxel. No fitted, learned or serialized radiance model.
namespace moment {
struct Sum {
    int x,y,z,m,rx,ry,rz,r,g,b;
};
struct alignas(16) Sample {
    V p; float weight;
    V eye; uchar4 rgb;
};
struct alignas(16) Plane {
    V n; float delta;
    float quality;
    int origin;
    float residual,cover;
};
struct Field {
    int w,d,nx,ny,nz,r,g,b;
};
struct Address {
    const int* rank;
    const int* bases;
    bool compact=false;
    __device__ int at(int id)const{
        int r=compact?compressed::local(rank,id):rank[id];
        return r<0?-1:bases[id/BS]+r;
    }
};
__device__ inline int local(int x,int y,int z){return (x&7)+((y&7)<<3)+((z&7)<<6);}
__device__ inline int neighbour(Grid g,int k,int b,int x,int y,int z){
    if(unsigned(x|y|z)>=8u){
        b=g.index[k+(x>>3)+(y>>3)*g.nx+(z>>3)*g.nx*g.ny];
        if(b<0)return -1;
    }
    return b*BS+local(x,y,z);
}
__device__ inline float sat(float x){return __saturatef(x);}
__device__ inline int rnd(float a){return __float2int_rn(a);}
__device__ inline float sq(float a){return a*a;}

// One bit per camera bucket is a conservative lower bound on distinct
// witnesses. The subsequent reductions use *all* the observations.
template<bool collect,bool grouped=false,bool compact=false>
__global__ void scatter(Grid g,Maps m,int* rank,const int* base,Sum* sums,float minimum,float power,unsigned* votes=nullptr){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=m.w || y>=m.h)return;
    int at=(v*m.h+y)*m.w+x;
    float z=m.z[at];
    if(!(z>m.zmin && z<m.zmax))return;
    float mass=m.conf?m.conf[at]:1.f;
    if(mass<minimum || !(mass>0))return;
    Camera c=m.cams[v];
    float u=(x+.5f)*m.step,t=(y+.5f)*m.step;
    V ray=c.ray(u,t),p=(c.center+ray*z)*(1.f/g.dx);
    int a=__float2int_rd(p.x-.5f),b=__float2int_rd(p.y-.5f),k=__float2int_rd(p.z-.5f);
    int bx=(a>>3)-g.x0,by=(b>>3)-g.y0,bz=(k>>3)-g.z0;
    if(bx<1||by<1||bz<1||bx>=g.nx-1||by>=g.ny-1||bz>=g.nz-1)return;
    int owner=g.index[g.key(bx,by,bz)];
    if(owner<0)return;
    int cell=owner*BS+local(a,b,k);
    if constexpr(!collect){
        if constexpr(compact)atomicOr(reinterpret_cast<unsigned*>(rank+compressed::slot(cell)),compressed::bit(cell));
        else atomicOr(reinterpret_cast<unsigned*>(rank+cell),1u<<(v&31));
    }else{
        int r=compact?compressed::local(rank,cell):rank[cell];
        if(r<0)return;
        int point=base[owner]+r;Sum* h=sums+point;
        V dp=p-V{a+1.f,b+1.f,k+1.f};
        int i=min(m.cw-1,int(u)/m.color_step),j=min(m.ch-1,int(t)/m.color_step);
        auto rgb=m.rgb+3ull*((v*m.ch+j)*m.cw+i);
        int q=max(1,rnd(16.f*fminf(7.f,__powf(mass,power)/(1.f+m.falloff*z*z))));
        V d=ray*(-128.f*q*rsqrtf(ray.norm2()));
        // Consecutive stereo pixels often land on the same measured site.
        // Group only identical destinations, after rounding each vote.
        // Any split into active subwarps has the same fixed-point sum.
#if __CUDA_ARCH__ >= 800
        if constexpr(grouped){
            unsigned same=__match_any_sync(__activemask(),cell);
            bool leader=__ffs(same)-1==int((threadIdx.y*blockDim.x+threadIdx.x)&31);
            int v_x=__reduce_add_sync(same,rnd(dp.x*(256*q)));
            int v_y=__reduce_add_sync(same,rnd(dp.y*(256*q)));
            int v_z=__reduce_add_sync(same,rnd(dp.z*(256*q)));
            int v_m=__reduce_add_sync(same,q);
            int v_rx=__reduce_add_sync(same,rnd(d.x));
            int v_ry=__reduce_add_sync(same,rnd(d.y));
            int v_rz=__reduce_add_sync(same,rnd(d.z));
            int v_r=__reduce_add_sync(same,q*int(rgb[0]));
            int v_g=__reduce_add_sync(same,q*int(rgb[1]));
            int v_b=__reduce_add_sync(same,q*int(rgb[2]));
            if(leader){
                if(votes)atomicOr(votes+point,witness::bucket(v));
                atomicAdd(&h->x,v_x);
                atomicAdd(&h->y,v_y);
                atomicAdd(&h->z,v_z);
                atomicAdd(&h->m,v_m);
                atomicAdd(&h->rx,v_rx);
                atomicAdd(&h->ry,v_ry);
                atomicAdd(&h->rz,v_rz);
                atomicAdd(&h->r,v_r);
                atomicAdd(&h->g,v_g);
                atomicAdd(&h->b,v_b);
            }
            return;
        }
#endif
        if(votes)atomicOr(votes+point,witness::bucket(v));
        atomicAdd(&h->x,rnd(dp.x*(256*q)));atomicAdd(&h->y,rnd(dp.y*(256*q)));atomicAdd(&h->z,rnd(dp.z*(256*q)));atomicAdd(&h->m,q);
        atomicAdd(&h->rx,rnd(d.x));atomicAdd(&h->ry,rnd(d.y));atomicAdd(&h->rz,rnd(d.z));
        atomicAdd(&h->r,q*int(rgb[0]));atomicAdd(&h->g,q*int(rgb[1]));atomicAdd(&h->b,q*int(rgb[2]));
    }
}
__global__ void offsets(int* rank,int* sizes,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int group=i>>4,j=i&15;
    int v=group<n?__popc(unsigned(rank[2*i])):0;
    int prefix=v;
    #pragma unroll
    for(int d=1;d<16;d*=2){
        int a=__shfl_up_sync(0xffffffff,prefix,d,16);
        if(j>=d)prefix+=a;
    }
    if(group<n){
        rank[2*i+1]=prefix-v;
        if(j==15)sizes[group]=prefix;
    }
}
__global__ void indices(int* rank,int* sizes,int views){
    __shared__ int temp[BS/32];
    int i=blockIdx.x*BS+threadIdx.x;
    int v=__popc(unsigned(rank[i]))>=views;
    int end=scan_block(v,temp);
    rank[i]=v?end-1:-1;
    if(threadIdx.x==BS-1)sizes[blockIdx.x]=end;
}
__global__ void compress(Address a,const Sum* sums,Sample* samples,int* location,float balance,const unsigned* votes){
    int cell=blockIdx.x*BS+threadIdx.x;
    int index=a.at(cell);
    if(index<0)return;
    Sum h=sums[index];
    float inv=1.f/max(h.m,1);
    Sample q;
    q.p=V{float(h.x),float(h.y),float(h.z)}*(inv/256.f);
    q.eye=V{float(h.rx),float(h.ry),float(h.rz)}*(inv/128.f);
    q.rgb=pack(V{float(h.r),float(h.g),float(h.b)}*inv);
    q.weight=__powf(fminf(256.f,h.m*.0625f),balance);
    if(votes)q.rgb.w=__popc(votes[index]);
    samples[index]=q;
    location[index]=cell;
}
struct Stats {
    float w,xx,yy,zz,xy,xz,yz;
    V mu,eye;
    __device__ void add(V d,V v,float a){
        w+=a;
        V r=d*a;
        mu=mu+r;eye=eye+v*a;
        xx+=r.x*d.x; yy+=r.y*d.y; zz+=r.z*d.z;
        xy+=r.x*d.y; xz+=r.x*d.z; yz+=r.y*d.z;
    }
    __device__ V adj(V n)const{
        return V{yy*zz-yz*yz,xz*yz-xy*zz,xy*yz-xz*yy}*n.x+
            V{xz*yz-xy*zz,xx*zz-xz*xz,xy*xz-yz*xx}*n.y+
            V{xy*yz-xz*yy,xy*xz-yz*xx,xx*yy-xy*xy}*n.z;
    }
    __device__ V solve(float& residual,float& support,float anisotropy=0.f){
        float inv=1.f/fmaxf(.00001f,w);
        mu=mu*inv;
        xx=xx*inv-mu.x*mu.x;yy=yy*inv-mu.y*mu.y;zz=zz*inv-mu.z*mu.z;
        xy=xy*inv-mu.x*mu.y;xz=xz*inv-mu.x*mu.z;yz=yz*inv-mu.y*mu.z;
        float trace=xx+yy+zz;
        float reg=fmaxf(.0002f,trace*.009f);
        xx+=reg;yy+=reg;zz+=reg;
        V n;
        if(anisotropy>0)n=axial::normal(*this,eye*inv,anisotropy);
        else{
            n=eye.unit();
            #pragma unroll
            for(int it=0;it<4;++it)n=adj(n).unit();
        }
        if(n.dot(eye)<0)n=n*(-1.f);
        residual=fmaxf(0.f,xx*n.x*n.x+yy*n.y*n.y+zz*n.z*n.z+2*(xy*n.x*n.y+xz*n.x*n.z+yz*n.y*n.z)-reg);
        // Product of the tangent variances divided by their sum.
        support=fmaxf(0.f,adj(n).dot(n)/(trace+reg*2));
        return n;
    }
};
#include "apron.inc"
// Robust plane fit around a measured cell. Later passes downweight points
// on a competing surface. All passes keep the original centroids fixed.
__global__ void fit(Grid g,Address a,int count,const Sample* s,const int* loc,Plane* planes,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int cell=loc[i],b=cell/BS,k=g.keys[b];
    int ix=cell&7,iy=(cell>>3)&7,iz=(cell>>6)&7;
    Sample q=s[i];
    V n=q.eye.unit();
    float delta=0,quality=0,res=0,cover=0;
    const float inv=1.f/(o.spread*o.spread),ib=1.f/(o.band*o.band);
    int h=o.radius;
    for(int pass=0;pass<o.passes;++pass){
        Stats m{};
        #pragma unroll 1
        for(int z=-h;z<=h;++z)for(int y=-h;y<=h;++y)for(int x=-h;x<=h;++x){
            int peer=neighbour(g,k,b,ix+x,iy+y,iz+z);
            if(peer<0)continue;
            int j=a.at(peer);if(j<0)continue;
            Sample r=s[j];
            V d=(r.p-q.p)+V{float(x),float(y),float(z)};
            float dd=d.norm2();
            float w=r.weight*__expf(-.5f*dd*inv);
            if(pass){
                float e=d.dot(n)-delta;
                float r2=e*e*ib;
                if(o.axial_loss>0){
                    float noise=axial::scale(r.eye,n,o.axial_loss);
                    r2/=noise;
                    w*=1.f+o.axial_weight*(1.f/noise-1.f);
                }
                w/=1.f+sq(r2);
            }
            m.add(d,r.eye,w);
        }
        // A separate pin on the measured centre is optional. Exclude
        // this pseudo-observation from the independent support count.
        float observed=m.w;
        if(o.axial_anchor>0)m.add(V{},q.eye,o.axial_anchor*q.weight);
        n=m.solve(res,cover,o.axial);
        delta=m.mu.dot(n);
        float ratio=res/(.01f+cover);
        quality=sat(cover/.21f)*sat((observed-q.weight)*.20f)*(.45f+.55f*sat(n.dot(m.eye)/(.5f*m.w+.001f)));
        quality/=1.f+o.rejection*(ratio+delta*delta);
    }
    if(o.shrink>0)condition(n,delta,quality,q.eye,res,cover,o);
    planes[i]={n,delta*o.smooth,quality*q.weight,cell,res,cover};
}

#include "radiometry.inc"
#include "neighborhood.inc"
#include "probe.inc"
#include "evidence.inc"
#include "consensus.inc"
#include "transport.inc"
#include "contact.inc"
#include "patches.inc"
#include "atlas.inc"
#include "order.inc"
#include "tiling.inc"
#include "caps.inc"
#include "rim.inc"
#include "harmonic.inc"
#include "reproduce.inc"
#include "affine.inc"
#include "panels.inc"
#include "flux.inc"
#include "sphere_fill.inc"
// Compact radial basis, bounded in world space. All concurrent sums use
// fixed-point integers, so launch scheduling does not change an output bit.
__global__ void deposit(Grid g,int count,const Sample* samples,const Plane* planes,Field* field,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Plane p=planes[i];
    if(!(p.quality>.001f))return;
    int at=p.origin,b=at/BS,k=g.keys[b];
    int ix=at&7,iy=(at>>3)&7,iz=(at>>6)&7;
    Sample a=samples[i];
    V n=p.n;
    V center=a.p+n*p.delta+V{ix+.5f,iy+.5f,iz+.5f};
    float r=o.reach,r2=r*r,ir2=1.f/r2;
    int x0=__float2int_ru(center.x-r),x1=__float2int_rd(center.x+r);
    int y0=__float2int_ru(center.y-r),y1=__float2int_rd(center.y+r);
    int z0=__float2int_ru(center.z-r),z1=__float2int_rd(center.z+r);
    #pragma unroll 1
    for(int z=z0;z<=z1;++z)for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
        V d=V{float(x),float(y),float(z)}-center;
        float dist=d.norm2();if(dist>=r2)continue;
        int target=neighbour(g,k,b,x,y,z);if(target<0)continue;
        float sd=d.dot(n);
        float mass=p.quality*normal_primitive::radial(dist*ir2,sd*sd*ir2,o);
        int w=rnd(512.f*fminf(mass,16.f));if(w<1)continue;
        Field* f=field+target;
        atomicAdd(&f->w,w);atomicAdd(&f->d,rnd(w*32.f*sd));
        atomicAdd(&f->nx,rnd(w*n.x*16.f));atomicAdd(&f->ny,rnd(w*n.y*16.f));atomicAdd(&f->nz,rnd(w*n.z*16.f));
        atomicAdd(&f->r,w*a.rgb.x);atomicAdd(&f->g,w*a.rgb.y);atomicAdd(&f->b,w*a.rgb.z);
    }
}
__global__ void finish(Grid g,const Field* f,MomentOptions o){
    int i=blockIdx.x*BS+threadIdx.x;
    Cell c{missing,make_uchar4(0,0,0,0)};
    float w=f[i].w;
    if(w>=512.f*o.strength){
        float k=1.f/w;
        V n=V{float(f[i].nx),float(f[i].ny),float(f[i].nz)}*(k/16.f);
        if(n.norm2()>=sq(o.coherence)){
            c.tsdf=f[i].d*(k/32.f)*g.dx;
            c.rgb=pack(V{float(f[i].r),float(f[i].g),float(f[i].b)}*k);
            c.rgb.w=max(1,int(byte(w/64.f)));
        }
    }
    g.cells[i]=c;
}
void reconstruct(Grid& g,Maps m,int& n,Gpu<int>& index,Gpu<int>& keys,Gpu<Cell>& cells,Data& data,Depth& d,const Options& opt,Record& rec,const vector<Camera>& cameras){
    Timer t;
    auto o=opt.moments;
    if(o.panel_outward>0.f){
        double q=layout::outward(cameras);
        if(q<o.panel_outward){o.panels=0;o.paint=0;}
        rec.metric("outward_fraction",q);
        rec.metric("consider_planes",o.panels!=0);
    }
    size_t nc=size_t(n)*BS;
    Gpu<int> rank(opt.bit_rank?nc/16:nc),base(n+1),counts(n+1);
    rank.zero();counts.zero();
    dim3 grid(ceildiv(m.w,32),ceildiv(m.h,8),m.n);
    if(opt.bit_rank){
        scatter<false,false,true><<<grid,dim3(32,8)>>>(g,m,rank.p,nullptr,nullptr,o.minimum,o.weight);
        offsets<<<ceildiv(n,16),256>>>(rank.p,counts.p,n);
    }else{
        scatter<false><<<grid,dim3(32,8)>>>(g,m,rank.p,nullptr,nullptr,o.minimum,o.weight);
        indices<<<n,BS>>>(rank.p,counts.p,o.views);
    }
    exclusive(counts.p,base.p,n+1);
    int count=base.at(n);
    require(count>0,"No measured cells");
    rec.metric("measured_sites",count);
    rec.stage("address",t);
    Gpu<Sum> sums(count);sums.zero();
    Gpu<unsigned> votes((o.witness||o.vicinity)?count:0);if(o.witness||o.vicinity)votes.zero();
    if(opt.fused_sums){
        int w=opt.fused_sums==1?32:opt.fused_sums==2?16:opt.fused_sums==3?8:4;
        dim3 tile(w,128/w),launch(ceildiv(m.w,tile.x),ceildiv(m.h,tile.y),m.n);
        if(opt.bit_rank)scatter<true,true,true><<<launch,tile>>>(g,m,rank.p,base.p,sums.p,o.minimum,o.weight,votes.p);
        else scatter<true,true><<<launch,tile>>>(g,m,rank.p,base.p,sums.p,o.minimum,o.weight,votes.p);
    }else if(opt.bit_rank)scatter<true,false,true><<<grid,dim3(32,8)>>>(g,m,rank.p,base.p,sums.p,o.minimum,o.weight,votes.p);
    else scatter<true><<<grid,dim3(32,8)>>>(g,m,rank.p,base.p,sums.p,o.minimum,o.weight,votes.p);
    sync_gpu();
    d.compact_slope.clear();d.slope.clear();if(!o.rim&&!o.paint&&!o.levelset&&!o.light_steps)data.rgb.clear();
    Address addr{rank.p,base.p,opt.bit_rank};
    Gpu<Sample> samples(count);Gpu<int> location(count);
    compress<<<n,BS>>>(addr,sums.p,samples.p,location.p,o.balance,votes.p);
    sums.clear();if(!o.vicinity)votes.clear();
    rec.stage("centroids",t);
    Gpu<Plane> planes(count);
    fit<<<ceildiv(count,128),128>>>(g,addr,count,samples.p,location.p,planes.p,o);
    if(o.shape<=0&&!o.pyramid&&!o.vicinity)rank.clear();
    location.clear();
    rec.stage("local_planes",t);
    if(o.light_steps){
        Gpu<ushort4> selection(count);
        if(o.probe)check<128,true,true><<<n,128>>>(g,m,base.p,samples.p,planes.p,o,selection.p);
        else check<128,true><<<n,128>>>(g,m,base.p,samples.p,planes.p,o,selection.p);
        rec.stage("check_visibility",t);
        if(o.light_taps==5)relocate<5><<<ceildiv(count,128),128>>>(g,m,planes.p,samples.p,selection.p,count,o);
        else if(o.light_taps==3)relocate<3><<<ceildiv(count,128),128>>>(g,m,planes.p,samples.p,selection.p,count,o);
        else relocate<1><<<ceildiv(count,128),128>>>(g,m,planes.p,samples.p,selection.p,count,o);
        rec.stage("radiometry",t);
        if(!o.rim&&!o.paint&&!o.levelset)data.rgb.clear();
    }else if(o.visible>0 || o.guard>0){
        if(o.parallax_pairs)check<128,false,false,false,true><<<n,128>>>(g,m,base.p,samples.p,planes.p,o);
        else if(o.probe)check<128,false,true><<<n,128>>>(g,m,base.p,samples.p,planes.p,o);
        else if(o.jet)check<128,false,false,true><<<n,128>>>(g,m,base.p,samples.p,planes.p,o);
        else check<128><<<n,128>>>(g,m,base.p,samples.p,planes.p,o);
        rec.stage("check_visibility",t);
    }
    if(!o.flux&&!o.sphere_levels&&!o.extrapolate&&!o.panels&&!o.rim&&!o.carve){d.z.clear();d.conf.clear();}
    if(o.vicinity){
        neighborhood::correct<<<ceildiv(count,128),128>>>(g,addr,count,samples.p,votes.p,planes.p,o);
        votes.clear();
        if(o.shape<=0&&!o.pyramid)rank.clear();
        rec.stage("neighborhood",t);
    }
    if(o.shape>0){
        Gpu<Plane> fine(count);
        for(int step=0;step<o.shape_passes;++step){
            reconcile<<<ceildiv(count,128),128>>>(g,addr,count,samples.p,planes.p,fine.p,o);
            std::swap(planes.p,fine.p);
        }
        if(!o.pyramid)rank.clear();
        rec.stage("surface_consensus",t);
    }
    if(o.levels>0||o.extrapolate||o.transport||o.apron||o.rim||o.pyramid){
        Gpu<patches::Model> second;
        if(o.pyramid){
            patches::prepare(g,m,n,addr,samples.p,planes.p,second,o,rec,t);
            if(o.structure&2){
                patches::guide<<<ceildiv(count,128),128>>>(g,second.p,samples.p,planes.p,count,o);
                rec.stage("structural_guide",t);
            }
            rank.clear();
            if(!o.flux&&!o.sphere_levels&&!o.extrapolate&&!o.panels&&!o.rim){d.z.clear();d.conf.clear();}
        }
        tile_field(g,n,count,samples.p,planes.p,o,cells,rec,t,opt.wide_refs,second.p);
        if(o.pyramid){
            if(!o.structure||(o.structure&1))patches::up<<<n,BS>>>(g,second.p,o);
            second.clear();rec.stage("patch_prolong",t);
        }
        if(o.contact)constraints::apply(g,n,count,samples.p,planes.p,o,rec,t);
        if(o.panels){
            base.clear();
            panels::apply(g,m,n,index,keys,cells,count,samples,planes,o,rec,t);
            if(o.paint)data.rgb.clear();
        }
        if(o.extrapolate){
            caps::apply(g,m,n,index,keys,cells,data,base.p,samples.p,planes.p,o,rec,t);
        }
        if(o.rim){
            planes.clear();samples.clear();
            rim::apply(g,m,n,index,keys,cells,data,o,rec,t);
            if(!o.levelset)data.rgb.clear();
            if(!o.flux&&!o.sphere_levels)data.alpha.clear();
        }
        if(o.sphere_levels){
            samples.clear();planes.clear();base.clear();rank.clear();
            sphere_fill::apply(g,m,n,index,keys,cells,data,o,rec,t);
            data.alpha.clear();
        }
        if(o.flux){
            samples.clear();planes.clear();base.clear();rank.clear();
            flux::apply(g,m,n,index,keys,cells,data,o,rec,t);
            data.alpha.clear();
        }
        d.z.clear();d.conf.clear();
        return;
    }
    base.clear();
    Gpu<Field> field(nc);field.zero();
    deposit<<<ceildiv(count,128),128>>>(g,count,samples.p,planes.p,field.p,o);
    planes.clear();samples.clear();
    rec.stage("deposit",t);
    cells.resize(nc);g.cells=cells.p;
    finish<<<n,BS>>>(g,field.p,o);
    field.clear();
    rec.stage("field",t);
}
} // namespace moment
