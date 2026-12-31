// Rasterize the support of each measured tangent into a compact list of
// 4^3 tiles. Reduce a target cell in registers. Every lane is responsible
// for exactly one lattice value. List order is immaterial (integer sums).
__device__ inline float sqdist(float x,float lo){
    float a=fmaxf(0.f,fabsf(x-(lo+1.5f))-1.5f);
    return a*a;
}
__device__ inline V centroid(Plane p,Sample s){
    int at=p.origin;
    return s.p+p.n*p.delta+V{(at&7)+.5f,((at>>3)&7)+.5f,((at>>6)&7)+.5f};
}
template<bool emit>
__global__ void bins(Grid g,int count,const Sample* s,const Plane* planes,MomentOptions o,
                     int* sizes,const int* starts,unsigned* refs,bool wide=false){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Plane p=planes[i];
    if(!(p.quality>.001f))return;
    int b=p.origin/BS,k=g.keys[b];
    V c=centroid(p,s[i]);
    float r=fmaxf(o.reach,o.atlas?o.atlas_range:o.apron),r2=r*r;
    int x0=__float2int_ru(c.x-r)>>2,x1=__float2int_rd(c.x+r)>>2;
    int y0=__float2int_ru(c.y-r)>>2,y1=__float2int_rd(c.y+r)>>2;
    int z0=__float2int_ru(c.z-r)>>2,z1=__float2int_rd(c.z+r)>>2;
    #pragma unroll 1
    for(int z=z0;z<=z1;++z)for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
        if(sqdist(c.x,x*4.f)+sqdist(c.y,y*4.f)+sqdist(c.z,z*4.f)>r2+1.e-5f)continue;
        int u=x>>1,v=y>>1,w=z>>1;
        if(abs(u)>1||abs(v)>1||abs(w)>1)continue;
        int peer=(u|v|w)?g.index[k+u+v*g.nx+w*g.nx*g.ny]:b;
        if(peer<0)continue;
        int tile=8*peer+(x&1)+2*(y&1)+4*(z&1);
        int t=atomicAdd(sizes+tile,1);
        if constexpr(emit)refs[starts[tile]+t]=wide?unsigned(i):unsigned(i)|(unsigned(13+u+3*v+9*w)<<27);
    }
}
__device__ inline float share(float u,int t){return __shfl_sync(0xffffffff,u,t);}
__device__ inline V share(V v,int t){return {share(v.x,t),share(v.y,t),share(v.z,t)};}
__device__ inline Cell value(Field a,Grid g,MomentOptions o,bool certified=false){
    Cell c{missing,make_uchar4(0,0,0,0)};
    float w=a.w;
    if(o.cross_mass>0.f&&w>0.f){
        float k=1.f/w;
        V n=V{float(a.nx),float(a.ny),float(a.nz)}*(k/16.f);
        int conf=rootcheck::encode(w/(512.f*o.strength),n.norm2()/sq(o.coherence),o);
        if(conf){
            c.tsdf=a.d*(k/32.f)*g.dx;
            c.rgb=pack(V{float(a.r),float(a.g),float(a.b)}*k);c.rgb.w=conf;
        }
        return c;
    }
    if(w>=512.f*o.strength){
        float k=1.f/w;
        V n=V{float(a.nx),float(a.ny),float(a.nz)}*(k/16.f);
        if(certified||n.norm2()>=sq(o.coherence)){
            c.tsdf=a.d*(k/32.f)*g.dx;
            c.rgb=pack(V{float(a.r),float(a.g),float(a.b)}*k);
            c.rgb.w=max(1,int(byte(w/64.f)));
        }
    }
    return c;
}
#include "crease.inc"
#include "side.inc"
#include "local_mode.inc"
template<bool extend,bool sharpen=false,bool local_fit=false,bool elevation=false,bool select_side=false>
__global__ void evaluate(Grid g,int tiles,const Sample* s,const Plane* planes,MomentOptions o,
                         const int* starts,const unsigned* refs,char4* slopes,bool wide,const patches::Model* frames=nullptr){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=tid>>6,lane=tid&31;
    if(tile>=tiles)return;
    int x=(tid&3)+(tile&1)*4,y=((tid>>2)&3)+(tile&2)*2,z=((tid>>4)&3)+(tile&4);
    int output=(tile>>3)*BS+local(x,y,z);
    atlas::Frame frame{};atlas::Regression estimate{};
    if constexpr(elevation)frame=atlas::lookup(g,output,frames,o);
    int to=starts[tile+1];
    Field a{};Extension e{};Envelope bound{};Mode mode{};Side side{};
    float r2=o.reach*o.reach,ir2=1.f/r2;
    for(int lo=starts[tile];lo<to;lo+=32){
        int t=lo+lane;
        V c{},n{};
        float quality=0,offset=0,amplitude=0;
        unsigned rgb=0,ord=0;
        if(t<to){
            unsigned item=refs[t];
            int i=wide?int(item):int(item&0x7ffffff);
            Plane p=planes[i];
            ord=wide?compressed::displacement(g.keys[tile>>3]-g.keys[p.origin/BS],g.nx,g.ny):item>>27;
            Sample q=s[i];
            c=centroid(p,q);
            n=p.n;
            quality=p.quality;
            if constexpr(elevation){offset=p.delta;amplitude=q.weight;}
            rgb=q.rgb.x+(q.rgb.y<<8)+(q.rgb.z<<16);
        }
        int limit=min(to-lo,32);
        #pragma unroll 1
        for(int h=0;h<limit;++h){
            V center=share(c,h),normal=share(n,h);
            float gain=share(quality,h);
            unsigned color=__shfl_sync(0xffffffff,rgb,h);
            int idx=__shfl_sync(0xffffffff,ord,h);
            V d=V{float(x+((idx%3)-1)*8),float(y+((idx/3)%3-1)*8),float(z+((idx/9)-1)*8)}-center;
            float dist=d.norm2();
            float sd=d.dot(normal);
            if constexpr(extend){
                if(dist<sq(o.apron))e.merge(d,normal,gain,sd,color,dist/sq(o.apron));
            }
            if constexpr(elevation){
                float delta=share(offset,h),sample=share(amplitude,h);
                if(dist<sq(o.atlas_range)&&frame.trust>.005f)
                    estimate.add(frame,d,dist,normal,gain,o,delta,sample);
            }
            if(dist>=r2)continue;
            float mass=gain*normal_primitive::radial(dist*ir2,sd*sd*ir2,o);
            int w=rnd(512.f*fminf(mass,16.f));
            if constexpr(local_fit)mode.add(dist,sd,w,o);
            if constexpr(sharpen)bound.add(d,sd,w);
            if constexpr(select_side)side.add(normal,sd,w);
            a.w+=w;a.d+=rnd(w*32.f*sd);
            a.nx+=rnd(w*normal.x*16.f);a.ny+=rnd(w*normal.y*16.f);a.nz+=rnd(w*normal.z*16.f);
            a.r+=w*(color&255);a.g+=w*((color>>8)&255);a.b+=w*(color>>16);
        }
    }
    bool certified=false;
    if constexpr(select_side)certified=side.apply(a,o);
    if constexpr(extend)a=e.select(a,o);
    if constexpr(local_fit)mode.apply(a,o);
    if constexpr(sharpen)bound.apply(a,o);
    if constexpr(elevation)estimate.correct(frame,a,o);
    g.cells[output]=o.transport?transport::start(a,o,slopes+output):value(a,g,o,certified);
    if(o.order)slopes[output]=slope_order::pack_dir(V{float(a.nx),float(a.ny),float(a.nz)});
}
void tile_field(Grid& g,int n,int count,const Sample* samples,const Plane* planes,MomentOptions o,
                Gpu<Cell>& cells,Record& rec,Timer& t,bool wide,const patches::Model* frames){
    int tiles=8*n;
    wide=wide||count>=(1<<27);
    rec.metric("wide_tile_refs",wide);
    Gpu<int> sizes(tiles+1),starts(tiles+1);
    sizes.zero();
    bins<false><<<ceildiv(count,128),128>>>(g,count,samples,planes,o,sizes.p,nullptr,nullptr);
    exclusive(sizes.p,starts.p,tiles+1);
    int total=starts.at(tiles);
    require(total>0,"Invalid reconstruction support");
    Gpu<unsigned> refs(total);
    sizes.zero();
    bins<true><<<ceildiv(count,128),128>>>(g,count,samples,planes,o,sizes.p,starts.p,refs.p,wide);
    sizes.clear();
    rec.metric("tile_refs",total);rec.stage("bins",t);
    cells.resize(size_t(n)*BS);g.cells=cells.p;
    Gpu<char4> slopes((o.transport||o.order)?cells.n:0);
    if(o.apron>0){
        evaluate<true><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide);
    }else if(o.atlas){
        if(o.crease)evaluate<false,true,false,true><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide,frames);
        else evaluate<false,false,false,true><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide,frames);
    }else if(o.normal_select||o.normal_guard){
        evaluate<false,false,false,false,true><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide);
    }else if(o.modal){
        if(o.crease)evaluate<false,true,true><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide);
        else evaluate<false,false,true><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide);
    }else if(o.crease){
        evaluate<false,true><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide);
    }else{
        evaluate<false><<<ceildiv(tiles,2),128>>>(g,tiles,samples,planes,o,starts.p,refs.p,slopes.p,wide);
    }
    sync_gpu();rec.stage("tiled_field",t);
    if(o.order){
        refs.clear();
        slope_order::run(g,n,slopes.p,o);
        rec.stage("signed_order",t);
    }
    if(o.transport){
        refs.clear();
        transport::run(g,n,slopes.p,o);
        sync_gpu();rec.stage("transport",t);
    }
}
