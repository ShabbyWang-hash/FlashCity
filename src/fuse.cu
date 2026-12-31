#include "layers.hpp"
#include "bit_rank.hpp"
#include "contact.hpp"
#include "axial.hpp"
#include "curvature.hpp"
#include "support_plane.hpp"
#include "crossing.hpp"
#include "order.hpp"
#include "contour.hpp"
#include "returns.hpp"
#include "parallax_pairs.hpp"
#include "plane_disagreement.hpp"
#include "normal_primitive.hpp"
#include "ray_jet.hpp"
#include "witness.hpp"
#include "sphere_fit.hpp"
#include "neighborhood.hpp"
#include "finite_ray.hpp"
#include "crease.hpp"
#include "patch_support.hpp"
#include "radiometry.hpp"
#include "layout.hpp"
#include "reach.hpp"
#include "outward.hpp"
#include "mesh.cuh"
#include "output.cuh"
#include "mc.inc"
#include <cub/device/device_scan.cuh>
#include <climits>
#include <limits>
namespace {
constexpr int B=8, BS=B*B*B;
constexpr float missing=std::numeric_limits<float>::max();
struct Cell {float tsdf;uchar4 rgb;};
struct Grid {
    int nx,ny,nz,x0,y0,z0;
    float dx;
    int *index, *keys;
    Cell *cells;
    int count()const{return nx*ny*nz;}
    __device__ int key(int x,int y,int z)const{return (z*ny+y)*nx+x;}
    __device__ int3 coord(int k)const{return {k%nx,(k/nx)%ny,k/(nx*ny)};}
    __device__ V pos(int3 b,int i)const{
        return {((b.x+x0)*B+(i&7)+.5f)*dx, ((b.y+y0)*B+((i>>3)&7)+.5f)*dx,
                ((b.z+z0)*B+(i>>6)+.5f)*dx};
    }
    __device__ int offset(int block,int i,int x,int y,int z)const{
        x+=(i&7); y+=((i>>3)&7); z+=(i>>6);
        if((x|y|z)>=B){
            const int k=keys[block];
            block=index[k+(x>>3)+(y>>3)*nx+(z>>3)*nx*ny];
            if(block<0)return -1;
        }
        return block*BS+(x&7)+((y&7)<<3)+((z&7)<<6);
    }
};
struct Maps {
    Channel<false> z;
    Channel<true> conf;
    const unsigned char *rgb;
    const Camera* cams;
    int w,h,step,n,iw,ih;
    float zmin,zmax,mu;
    int min_weight;bool z_distance;
    float free_weight,falloff;
    int color_step,cw,ch;
    float tail;int footprint;
    const short2* slopes;
    int fusion;
    float min_cos,incidence;
    const char2* compact_slope=nullptr;
    __device__ bool oriented()const{return compact_slope || slopes;}
    __device__ float2 gradient(int i)const{
        if(compact_slope){
            char2 q=compact_slope[i];
            return {q.x*abs(int(q.x))*(1.f/2048),q.y*abs(int(q.y))*(1.f/2048)};
        }
        short2 q=slopes[i];
        return {q.x*(1.f/4096),q.y*(1.f/4096)};
    }
};
Grid bounds(const Scene& s,const Options& o) {
    V lo{1e20f,1e20f,1e20f},hi=lo*(-1.f);
    for(auto& c:s.cams)for(float z:{0.f,o.zmax})for(int y:{0,s.h})for(int x:{0,s.w}){
        V q=c.world(float(x),float(y),z);
        lo={std::min(lo.x,q.x),std::min(lo.y,q.y),std::min(lo.z,q.z)};
        hi={std::max(hi.x,q.x),std::max(hi.y,q.y),std::max(hi.z,q.z)};
    }
    float d=1.f/(o.voxel*B);
    require(std::isfinite(lo.norm2()) && std::isfinite(hi.norm2()) &&
        std::max(lo.norm(),hi.norm())*d<1.e8f, "Extent outside representable grid. Recenter the scene or increase cell size.");
    Grid g{};g.dx=o.voxel;
    g.x0=int(floorf(lo.x*d))-3; g.y0=int(floorf(lo.y*d))-3; g.z0=int(floorf(lo.z*d))-3;
    g.nx=int(ceilf(hi.x*d))+3-g.x0;g.ny=int(ceilf(hi.y*d))+3-g.y0;g.nz=int(ceilf(hi.z*d))+3-g.z0;
    require(g.nx>0 && g.ny>0 && g.nz>0 && double(g.nx)*g.ny*g.nz<500000000,"Volume too large; increase voxel size or reduce zmax");
    return g;
}

// Mark only blocks touching measurements, including a halo for edge interpolation.
__global__ void activate(Grid g,Maps m,int stride){
    int x=(blockIdx.x*blockDim.x+threadIdx.x)*stride, y=(blockIdx.y*blockDim.y+threadIdx.y)*stride, i=blockIdx.z;
    if(x>=m.w || y>=m.h)return;
    float z=m.z[(i*m.h+y)*m.w+x];
    if(!(z>m.zmin && z<m.zmax))return;
    V p=m.cams[i].world((x+.5f)*m.step,(y+.5f)*m.step,z)*(1.f/(B*g.dx));
    constexpr float halo=1.25f/B;
    int x0=__float2int_rd(p.x-halo)-g.x0, y0=__float2int_rd(p.y-halo)-g.y0, z0=__float2int_rd(p.z-halo)-g.z0;
    int x1=__float2int_rd(p.x+halo)-g.x0, y1=__float2int_rd(p.y+halo)-g.y0, z1=__float2int_rd(p.z+halo)-g.z0;
    if(x0<1||y0<1||z0<1||x1>=g.nx-1||y1>=g.ny-1||z1>=g.nz-1)return;
    for(int k=z0;k<=z1;++k)for(int j=y0;j<=y1;++j)for(int l=x0;l<=x1;++l) {
        int* slot=g.index+g.key(l,j,k);
        if(*slot==0)atomicExch(slot,1);
    }
}
__global__ void assign_blocks(Grid g,const int* ids,int n){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    if(g.index[k]){int v=ids[k];g.keys[v]=k;g.index[k]=v;}
    else g.index[k]=-1;
}
template<typename T>
void exclusive(T* in,T* out,int n) {
    size_t nb=0;
    GPU(cub::DeviceScan::ExclusiveSum(nullptr,nb,in,out,n));
    Gpu<unsigned char> temp(nb);
    GPU(cub::DeviceScan::ExclusiveSum(temp.p,nb,in,out,n));
}
int compact_blocks(Grid& g,Gpu<int>& index,Gpu<int>& keys){
    int n=g.count();
    Gpu<int> ids(n+1);
    exclusive(index.p,ids.p,n+1);
    int blocks=ids.at(n);
    require(blocks>0 && blocks<INT_MAX/BS, "No valid depths or too many active blocks");
    keys.resize(blocks);g.keys=keys.p;
    assign_blocks<<<ceildiv(n,256),256>>>(g,ids.p,n);
    return blocks;
}
int make_blocks(Grid& g,Maps m,Gpu<int>& index,Gpu<int>& keys){
    int n=g.count();
    index.resize(n+1);index.zero();g.index=index.p;
    int stride=m.step>=2?1:3;
    activate<<<dim3(ceildiv(m.w,32*stride),ceildiv(m.h,8*stride),m.n),dim3(32,8)>>>(g,m,stride);
    return compact_blocks(g,index,keys);
}
__device__ bool overlaps(Camera c,V center,float r,Maps m) {
    V q=c.camera(center);
    if(q.z+r<m.zmin || q.z-r>m.zmax+m.mu*m.tail) return false;
    float z=q.z+r;
    return (q.x+r)*c.fx>=-c.cx*z && (q.x-r)*c.fx<(m.iw-c.cx)*z &&
           (q.y+r)*c.fy>=-c.cy*z && (q.y-r)*c.fy<(m.ih-c.cy)*z;
}
__device__ unsigned char byte(float x){return static_cast<unsigned char>(fminf(255.f,fmaxf(0.f,x+.5f)));}
__device__ uchar4 pack(V p){return make_uchar4(byte(p.x),byte(p.y),byte(p.z),255);}
__device__ V unpack(uchar4 p){return {float(p.x),float(p.y),float(p.z)};}

// One CTA owns an entire 8^3 block. Compact visible cameras in source order,
// then integrate each voxel locally. No global atomic accumulation.
template<bool color,bool multi,bool plane>
__global__ void integrate(Grid g,Maps m){
    __shared__ int prefix[BS/32+1], indices[BS];
    int b=blockIdx.x, i=threadIdx.x;
    int3 bc=g.coord(g.keys[b]);
    V center=g.pos(bc,0)+V{3.5f,3.5f,3.5f}*g.dx;
    V p=g.pos(bc,i);
    float sum=0.f,weight=0.f,ws=0.f;
    int support=0;float mass=0;
    V col{0,0,0};
    for(int base=0;base<m.n;base+=BS){
        int j=base+i;
        bool visit=j<m.n && overlaps(m.cams[j],center,7.f*g.dx,m);
        unsigned mask=__ballot_sync(0xffffffff,visit);
        if(!(i&31))prefix[i>>5]=__popc(mask);
        __syncthreads();
        if(i==0) {
            int n=0;
            #pragma unroll
            for(int k=0;k<BS/32;++k){int a=prefix[k];prefix[k]=n;n+=a;}
            prefix[BS/32]=n;
        }
        __syncthreads();
        if(visit)indices[prefix[i>>5]+__popc(mask&((1u<<(i&31))-1))]=j;
        __syncthreads();
        for(int h=0;h<prefix[BS/32];++h){
            int v=indices[h];
            Camera c=m.cams[v];
            V q=c.camera(p);
            if(q.z<m.zmin || q.z>m.zmax+m.mu*m.tail)continue;
            float inv=__frcp_rn(q.z), x=q.x*inv,y=q.y*inv;
            float u=x*c.fx+c.cx,t=y*c.fy+c.cy;
            if(u<0 || t<0 || u>=m.iw || t>=m.ih)continue;
            float sx=u/m.step,sy=t/m.step;
            int num=multi?(m.footprint==1?4:m.footprint==2?5:9):1;
            float ray=m.z_distance?1.f:sqrtf(1.f+x*x+y*y);
            float nearby=0.f;
            // Interpolate signed constraints rather than raw depths. Near and
            // distant rays on opposite sides of an occlusion remain separate.
            #pragma unroll 1
            for(int j=0;j<num;++j){
                int ix=int(sx),iy=int(sy);float fw=1.f;
                if(multi){
                    if(m.footprint==1){
                        ix=__float2int_rd(sx-.5f)+(j&1);
                        iy=__float2int_rd(sy-.5f)+(j>>1);
                        fw=(1.f-fabsf(sx-ix-.5f))*(1.f-fabsf(sy-iy-.5f));
                    }else if(m.footprint==2){
                        int step=max(1,min(4,__float2int_rn(.42f*g.dx*c.fx*inv/m.step)));
                        ix+=step*((j==1)-(j==2));iy+=step*((j==3)-(j==4));
                        fw=j==0?.4f:.15f;
                    }else{
                        int dx=j%3-1,dy=j/3-1;
                        ix+=dx;iy+=dy;
                        fw=(dx?.25f:.5f)*(dy?.25f:.5f);
                    }
                    if(ix<0||iy<0||ix>=m.w||iy>=m.h||fw<.001f)continue;
                }
                int at=(v*m.h+iy)*m.w+ix;
            float z=m.z[at];
            if(!(z>m.zmin && z<m.zmax))continue;
            float sd=(z-q.z)*ray;
            if(plane){
                // For a measured pixel with ray R0=(x0,y0,1), encode N so
                // that N.R0=1. Its plane is N.X=z and its camera-Z at a
                // different ray R is exactly z/(N.R).
                float2 slope=m.gradient(at);
                float ax=slope.x,ay=slope.y;
                float x0=((ix+.5f)*m.step-c.cx)/c.fx;
                float y0=((iy+.5f)*m.step-c.cy)/c.fy;
                float az=1.f-ax*x0-ay*y0;
                float factor=1.f+ax*(x-x0)+ay*(y-y0);
                float leninv=rsqrtf(ax*ax+ay*ay+az*az);
                float cosang=fminf(1.f,factor*leninv*rsqrtf(1.f+x*x+y*y));
                float adj=m.fusion==4?1.f:factor;
                if(adj<.8f||adj>1.2f||cosang<.035f)continue;
                sd=(z/adj-q.z)*ray;
                if(m.fusion>=2)sd*=m.fusion==2?cosang:fmaxf(m.min_cos,cosang);
                fw*=1.f+m.incidence*(cosang-1.f);
            }
            if(sd<=-m.mu*m.tail)continue;
            float w=fw*(m.conf?m.conf[at]:1.f);
            if(sd<=-m.mu){
                w*=(sd+m.tail*m.mu)/((m.tail-1.f)*m.mu);
                sd=-m.mu;
            }
            // Free space is a one-sided constraint. Downweight rays that saw
            // a distant background when estimating the local zero crossing.
            if(sd>m.mu) w*=m.free_weight;
            if(m.falloff>0.f) w/=1.f+m.falloff*z*z;
            sum+=w*fminf(sd,m.mu);weight+=w;
            if(sd<m.mu){
                nearby+=fw;
                mass+=w;
                if(color){
                    auto rgb=m.rgb+3ull*((v*m.ch+int(t)/m.color_step)*m.cw+int(u)/m.color_step);
                    float a=w/(1+sd*sd/(g.dx*g.dx));
                    col=col+V{float(rgb[0]),float(rgb[1]),float(rgb[2])}*a;ws+=a;
                }
            } 
            }
            support+=nearby>.05f;
        }
        __syncthreads();
    }
    Cell out;
    out.tsdf=(support>=m.min_weight && weight>0)?sum/weight:missing;
    out.rgb=(color && ws>0)?pack(col*(1.f/ws)):make_uchar4(175,175,175,255);
    // Preserve a quantized count of credible observations independently
    // of the number of rays that saw only free space.
    out.rgb.w=mass>0?max(1,int(byte(mass*8))):0;
    g.cells[b*BS+i]=out;
}

template<bool plane>
void accumulate_impl(Grid g, Maps m, int n, bool color){
    if(m.footprint){
        if(color)integrate<true,true,plane><<<n,BS>>>(g,m);
        else integrate<false,true,plane><<<n,BS>>>(g,m);
    }else{
        if(color)integrate<true,false,plane><<<n,BS>>>(g,m);
        else integrate<false,false,plane><<<n,BS>>>(g,m);
    }
}
void accumulate_grid(Grid g,Maps m,int n,bool color){
    if(m.slopes||m.compact_slope)accumulate_impl<true>(g,m,n,color);
    else accumulate_impl<false>(g,m,n,color);
}

// Marching cubes. Share exactly one vertex per intersected grid edge.
__device__ __constant__ int3 corners[8]={{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
__device__ __constant__ int lower[12]={0,1,3,0,4,5,7,4,0,1,2,3};
__device__ __constant__ int axis[12]={0,1,0,1,0,1,0,1,2,2,2,2};
struct Pair {
    int nv,nf;
    HD Pair operator+(Pair o)const{return {nv+o.nv,nf+o.nf};}
};
__device__ int slot(Grid g,int b,int i,int corner) {
    int3 d=corners[corner];return g.offset(b,i,d.x,d.y,d.z);
}
#include "contour.inc"
template<bool certify,bool filtered=false>
__global__ void classify(Grid g,unsigned* edges,unsigned char* codes,int corners_needed,float support_needed,
                         float mass=0,float average=0) {
    int b=blockIdx.x,i=threadIdx.x,at=b*BS+i;
    if constexpr(filtered)if(!codes[at])return;
    codes[at]=0;
    float v=g.cells[at].tsdf;
    if(v==missing)return;
    rootcheck::Sample sample[8];
    if constexpr(certify)sample[0]={v,g.cells[at].rgb.w};
    int code=v>0;
    int support=g.cells[at].rgb.w,observed=support>0;
    #pragma unroll
    for(int j=1;j<8;++j){
        int k=slot(g,b,i,j);
        if(k<0)return;
        float z=g.cells[k].tsdf;
        if(z==missing)return;
        int w=g.cells[k].rgb.w;
        if constexpr(certify)sample[j^((j&2)>>1)]={z,w};
        support+=w;
        observed+=w>0;
        code|=int(z>0)<<j;
    }
    if(code==0||code==255||observed<corners_needed||support<support_needed*64.f)return;
    if constexpr(certify)if(!rootcheck::supported(sample,mass,average))return;
    codes[at]=code;
    int seen=0;
    for(int j=0;j<15 && tri[code][j]>=0;++j) {
        int edge=tri[code][j];
        if(seen&(1<<edge)) continue;
        seen|=1<<edge;
        atomicOr(edges+slot(g,b,i,lower[edge]),1u<<axis[edge]);
    }
}
__device__ int nfaces(int code){
    if(!code)return 0;
    #pragma unroll
    for(int i=1;i<5;++i)if(tri[code][i*3]<0)return i;
    return 5;
}
__device__ int scan_block(int a,int *tmp) {
    int lane=threadIdx.x&31,w=threadIdx.x>>5;
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        int x=__shfl_up_sync(0xffffffff,a,d);
        if(lane>=d)a+=x;
    }
    if(lane==31)tmp[w]=a;
    __syncthreads();
    if(w==0){
        int b=lane<BS/32?tmp[lane]:0;
        #pragma unroll
        for(int d=1;d<BS/32;d*=2) {
            int x=__shfl_up_sync(0xffffffff,b,d);
            if(lane>=d)b+=x;
        }
        if(lane<BS/32)tmp[lane]=b;
    }
    __syncthreads();
    return a+(w?tmp[w-1]:0);
}
__global__ void edge_offsets(unsigned* edges,const unsigned char* codes,Pair* counts) {
    __shared__ int tmp[BS/32];
    int i=threadIdx.x,at=blockIdx.x*BS+i;
    unsigned e=edges[at];
    int n=__popc(e)+(nfaces(codes[at])<<16);
    int sum=scan_block(n,tmp);
    // Both offsets are local to a block. Max 1536 vertices, 2560 faces.
    edges[at]=e|((sum-n)<<3);
    if(i==BS-1)counts[blockIdx.x]={sum&65535,sum>>16};
}
__global__ void emit(Grid g,const unsigned* edges,const unsigned char* codes,
                     const Pair* base,Vertex* verts,Face* faces) {
    int b=blockIdx.x, i=threadIdx.x,at=b*BS+i;
    unsigned e=edges[at];
    if(e&7){
        int v=base[b].nv+((e>>3)&65535);
        V p=g.pos(g.coord(g.keys[b]),i);
        Cell a=g.cells[at];
        #pragma unroll
        for(int j=0;j<3;++j)if(e&(1<<j)){
            int k=g.offset(b,i,j==0,j==1,j==2);
            Cell d=g.cells[k];float t=a.tsdf/(a.tsdf-d.tsdf);
            t=fminf(.9999f,fmaxf(.0001f,t));
            V pt=p+V{float(j==0),float(j==1),float(j==2)}*(t*g.dx);
            uchar4 c=pack(unpack(a.rgb)*(1-t)+unpack(d.rgb)*t);
            verts[v++]={pt,c.x,c.y,c.z,0};
        }
    }
    int code=codes[at];if(!code)return;
    int f=base[b].nf+(e>>19);
    for(int j=0;j<15 && tri[code][j]>=0;j+=3) {
        int ids[3];
        #pragma unroll
        for(int l=0;l<3;++l) {
            int edge=tri[code][j+l], k=slot(g,b,i,lower[edge]);
            unsigned mask=edges[k];
            ids[l]=base[k/BS].nv+((mask>>3)&65535)+__popc(mask&((1<<axis[edge])-1));
        }
        faces[f++]={ids[0],ids[1],ids[2]};
    }
}

#include "dualnet.cuh"

// Keep natural alignment in compute kernels. Pack only the output chunks.
__global__ void to_ply(const Vertex* v,PlyVertex* packed,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Vertex a=v[i];packed[i]={a.p,a.r,a.g,a.b};
}
__global__ void to_ply(const Face* f,PlyFace* packed,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Face a=f[i];packed[i]={3,a.a,a.b,a.c};
}
template<class Packed,class T> void write_buffer(Output& f,const Gpu<T>& buf,size_t limit) {
    const size_t chunk=std::min(buf.n,limit);
    Gpu<Packed> device(chunk);

    for(size_t i=0;i<buf.n;i+=chunk) {
        int n=std::min(chunk,buf.n-i);
        to_ply<<<ceildiv(n,256),256>>>(buf.p+i,device.p,n);
        f.transfer(device.p,n*sizeof(Packed));
    }
}
using Staged=std::unique_ptr<Output>;
size_t packet_size(const Options& o){
    return o.packet_kb?size_t(o.packet_kb)*1024/sizeof(PlyVertex):(o.writers?1<<19:1<<20);
}
Staged stage(const Options& o,size_t bytes){
    if(bytes<16ull*1024*1024 || bytes>(4ull<<30))return {};
    std::error_code ec;
    auto free=fs::space(o.out,ec);
    if(ec || free.available<bytes*2+(128ull<<20))return {};
    return std::make_unique<Output>(o.out/"mesh.ply","",bytes,o.writers,packet_size(o)*sizeof(PlyVertex),true,o.prepare_output);
}
void write_ply(const Options& o,const Gpu<Vertex>& verts,const Gpu<Face>& faces,Staged& staged){
    std::ostringstream f;
    f<<"ply\nformat binary_little_endian 1.0\ncomment FastTwinScape\nelement vertex "<<verts.n
     <<"\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face "
     <<faces.n<<"\nproperty list uchar int vertex_indices\nend_header\n";
    size_t limit=packet_size(o);
    if(staged){
        staged->header(f.str(),verts.n*sizeof(PlyVertex)+faces.n*sizeof(PlyFace));
        write_buffer<PlyVertex>(*staged,verts,limit);write_buffer<PlyFace>(*staged,faces,limit);
        staged->finish();
        return;
    }
    size_t capacity=std::max(std::min(verts.n,limit)*sizeof(PlyVertex),std::min(faces.n,limit)*sizeof(PlyFace));
    Output sink(o.out/"mesh.ply",f.str(),verts.n*sizeof(PlyVertex)+faces.n*sizeof(PlyFace),o.writers,capacity,o.mapped_output,o.prepare_output);
    write_buffer<PlyVertex>(sink,verts,limit);write_buffer<PlyFace>(sink,faces,limit);sink.finish();
}
void triangulate(Grid g,int n,Gpu<int>& index,Gpu<int>& keys,Gpu<Cell>& cells,const Options& o,Record& rec,Staged staged={}){
    Timer t;
    Gpu<Vertex> verts;
    Gpu<Face> faces;
    if(o.net){
        dualnet::extract(g,n,verts,faces,o,rec);
        rec.stage("dual_net",t);
    }else{
    size_t nc=size_t(n)*BS;
    Gpu<unsigned> edges(nc);edges.zero();
    Gpu<unsigned char> codes(nc);
    Gpu<Pair> counts(n+1),bases(n+1);counts.zero();
    if(o.moments.contour){
        contour_gpu::regularize(g,edges,codes,n,o.moments);
        sync_gpu();rec.stage("contour_regularization",t);
        classify<false,true><<<n,BS>>>(g,edges.p,codes.p,0,0);
    }else if(o.moments.cross_mass>0.f)classify<true><<<n,BS>>>(g,edges.p,codes.p,0,0,o.moments.cross_mass,o.moments.cross_average);
    else classify<false><<<n,BS>>>(g,edges.p,codes.p,o.corners,o.support);
    edge_offsets<<<n,BS>>>(edges.p,codes.p,counts.p);
    exclusive(counts.p,bases.p,n+1);
    Pair total=bases.at(n);
    require(total.nv>0 && total.nf>0,"Empty mesh. Check confidence and scene scale.");

    verts.resize(total.nv);faces.resize(total.nf);
    emit<<<n,BS>>>(g,edges.p,codes.p,bases.p,verts.p,faces.p);
    rec.stage("marching_cubes",t);
    }
    cells.clear();index.clear();keys.clear();
    if(o.stage_ply==1){
        staged=stage(o,512+verts.n*sizeof(PlyVertex)+faces.n*sizeof(PlyFace));
        rec.stage("prepare_mesh",t);
    }
    refine_mesh(verts,faces,o,rec);
    rec.metric("vertices",verts.n);rec.metric("faces",faces.n);
    t=Timer{};
    write_ply(o,verts,faces,staged);
    rec.stage("write_ply",t);
}

} // namespace

#include "moments.inc"
#include "support_plane.inc"
void fuse(const Scene& s,Data& data,Depth& d,const Options& o,Record& rec){
    Timer t;
    Grid g=bounds(s,o);
    Maps m{d.values(),d.weights(),data.rgb.p,data.cams.p,d.w,d.h,d.step,s.n(),s.w,s.h,o.zmin,o.zmax,o.trunc,o.min_weight,o.z_distance,o.free_weight,o.falloff,data.rgb_step,data.cw(),data.ch(),o.tail,o.footprint,d.slope.p,o.plane_fusion,o.min_cos,o.incidence,d.compact_slope.p};
    Gpu<int> index, keys;
    int n=make_blocks(g,m,index,keys);
    rec.metric("blocks",n);rec.stage("allocate_volume",t);
    size_t nc=size_t(n)*BS;
    Gpu<Cell> cells;
    if(o.moments.enabled){
        Staged staged;
        if(o.stage_ply>1){
            staged=stage(o,size_t(n)*o.stage_ply);
            rec.stage("prepare_mesh",t);
        }
        Gpu<unsigned> layer;
        pavement::Frame frame{};
        if(o.pavement)frame=pavement::build(g,m,d,o,layer,rec,t);
        moment::reconstruct(g,m,n,index,keys,cells,data,d,o,rec,s.cams);
        if(o.pavement){
            Timer final_plane;
            pavement::Options2D rule{};
            rule.shift=o.pavement_shift;rule.join=o.pavement_join;rule.clip=o.pavement_clip;
            pavement::merge<<<n,BS>>>(g,frame,layer.p,rule);
            layer.clear();sync_gpu();rec.stage("pavement_join",final_plane);
        }
        if(o.moments.affine)moment::affine::apply(g,n,o.moments,rec);
        if(o.moments.harmonic)moment::harmonic::apply(g,n,o.moments,rec);
        if(o.moments.reproduce)moment::reproduce::apply(g,cells,n,o.moments,rec);
        triangulate(g,n,index,keys,cells,o,rec,std::move(staged));
        return;
    }
    cells.resize(nc);g.cells=cells.p;
    accumulate_grid(g,m,n,o.color);
    sync_gpu();
    d.z.clear(); d.conf.clear(); d.slope.clear();data.rgb.clear();
    rec.stage("integrate",t);
    triangulate(g,n,index,keys,cells,o,rec);
}
#include "derivative.cuh"
