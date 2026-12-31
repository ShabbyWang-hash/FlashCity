// Bounded object continuation. Preserve the fine signed field, use a
// hierarchy of algebraic sphere fits only where spatial support is missing.
// No marching-cubes vertex or fragment needs to be sent back to the CPU.
namespace sphere_fill {
using sphere_fit::Bins;
using sphere_fit::Field;
using sphere_fit::Sum;
struct Pyramid {
    int3 first;
    int step,levels;
    Bins layers[4];
};
__global__ void bounds(Grid g,int* box){
    int b=blockIdx.x;
    __shared__ int used;
    if(!threadIdx.x)used=0;
    __syncthreads();
    bool near=fabsf(g.cells[b*BS+threadIdx.x].tsdf)<1.5f*g.dx;
    if(__any_sync(0xffffffff,near)&&!(threadIdx.x&31))atomicExch(&used,1);
    __syncthreads();
    if(threadIdx.x||!used)return;
    int3 u=g.coord(g.keys[b]);
    atomicMin(box+0,u.x);atomicMin(box+1,u.y);atomicMin(box+2,u.z);
    atomicMax(box+3,u.x);atomicMax(box+4,u.y);atomicMax(box+5,u.z);
}
__device__ inline float reduce(float x,int lanes){
    for(int k=lanes/2;k>0;k>>=1)x+=__shfl_xor_sync(0xffffffff,x,k);
    return x;
}
__device__ inline V reduce3(V p,int lanes){
    return {reduce(p.x,lanes),reduce(p.y,lanes),reduce(p.z,lanes)};
}
template<int S>
__global__ void roots(Grid g,Pyramid grid){
    // Each bin owns a whole block of S^3 lattice corners. An edge in the
    // positive direction has exactly one owner. On a plane, projected root
    // density along axis i is |n_i|. Weight by |n_i| to recover unit area.
    constexpr int width=8/S,lanes=S==4?32:8;
    int b=blockIdx.x,lane=threadIdx.x%lanes,d=threadIdx.x/lanes;
    int x=d%width,y=d/width%width,z=d/(width*width);
    int3 u=g.coord(g.keys[b]);
    Bins layer=grid.layers[0];
    int U=(u.x-grid.first.x)*width+x,J=(u.y-grid.first.y)*width+y,K=(u.z-grid.first.z)*width+z;
    Sum s{};
    for(int a=lane;a<S*S*S;a+=lanes){
        int X=a%S,Y=a/S%S,Z=a/(S*S);
        int j=local(x*S+X,y*S+Y,z*S+Z);
        float t=g.cells[b*BS+j].tsdf;
        if(fabsf(t)>1.5f*g.dx)continue;
        float slopes[3],positive[3];int mask=0;
        #pragma unroll
        for(int k=0;k<3;++k){
            int lo=flux::adjacent(g,b,j,k,-1),hi=flux::adjacent(g,b,j,k,1);
            float r=lo<0?missing:g.cells[lo].tsdf;
            float v=hi<0?missing:g.cells[hi].tsdf;
            positive[k]=v;
            if(v!=missing&&((v<0)!=(t<0)))mask|=1<<k;
            slopes[k]=((v!=missing?v:t)-(r!=missing?r:t))/max(1,(r!=missing)+(v!=missing));
        }
        if(!mask)continue;
        V normal=V{slopes[0],slopes[1],slopes[2]}.unit();
        V q{X+.5f-S*.5f,Y+.5f-S*.5f,Z+.5f-S*.5f};
        #pragma unroll
        for(int k=0;k<3;++k)if(mask&(1<<k)){
            float f=t/(t-positive[k]);
            V h=V{float(k==0),float(k==1),float(k==2)};
            float weight=normal.dot(h)*(positive[k]>t?1.f:-1.f);
            if(weight>0)s.record((q+h*f)*(1.f/S),normal,weight*(1.f/(S*S)));
        }
    }
    s.p=reduce3(s.p,lanes);s.n=reduce3(s.n,lanes);
    s.m=reduce(s.m,lanes);s.pp=reduce(s.pp,lanes);s.np=reduce(s.np,lanes);
    if(!lane&&layer.inside(U,J,K))layer.data[layer.at(U,J,K)]=s;
}
__global__ void collapse(Bins a,Bins b){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=b.size())return;
    int x=i%b.nx,y=i/b.nx%b.ny,z=i/(b.nx*b.ny);
    Sum q{};
    #pragma unroll
    for(int j=0;j<8;++j){
        int u=j&1,v=(j>>1)&1,w=j>>2;
        if(a.inside(2*x+u,2*y+v,2*z+w))
            q.merge(a.data[a.at(2*x+u,2*y+v,2*z+w)],{.5f*u-.25f,.5f*v-.25f,.5f*w-.25f},.5f,.25f);
    }
    b.data[i]=q;
}
__global__ void convolve(Bins a,Sum* target,int axis){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<a.size())target[j]=a.blur(j,axis);
}
__global__ void extend(Grid g,Pyramid grid,Maps m,const unsigned char* alpha,MomentOptions o){
    int b=blockIdx.x,j=threadIdx.x,i=b*BS+j;
    Cell old=g.cells[i];
    bool measured=old.tsdf!=missing;
    if(measured&&o.sphere_mix==0.f)return;
    int3 u=g.coord(g.keys[b]);
    V pos{(u.x-grid.first.x)*8+(j&7)+.5f,(u.y-grid.first.y)*8+((j>>3)&7)+.5f,(u.z-grid.first.z)*8+(j>>6)+.5f};
    sphere_fit::Options cfg{o.sphere_bend,o.sphere_limit,o.sphere_support,o.sphere_mismatch,
                            o.sphere_lock,o.sphere_cos,o.sphere_penalty,2.1f};
    Field result{};
    for(int k=0;k<grid.levels;++k){
        int step=grid.step<<k;
        V h=pos*(1.f/step)-V{.5f,.5f,.5f};
        Sum s=grid.layers[k].query(h);
        if(s.m<cfg.minimum*.12f)continue;
        Field part=sphere_fit::estimate(s,step,cfg);
        if(part.weight<cfg.minimum*.12f)continue;
        if(fabsf(part.distance)>3.5f+step*cfg.band)break;
        result=sphere_fit::combine(result,part,cfg);
        if(result.weight>=cfg.confidence||measured)break;
    }
    if(result.weight<cfg.minimum||fabsf(result.distance)>2.8f)return;
    if(measured){
        float r=old.tsdf/g.dx,shift=result.distance-r;
        float amount=o.sphere_mix*sat(result.weight/cfg.confidence)/(1.f+sq(shift/o.level_clip));
        g.cells[i].tsdf=old.tsdf+(amount*shift)*g.dx;
        return;
    }
    // Check the same nearby surface across views, independent of whether
    // there was support in the cell containing this particular lattice site.
    V normal=result.normal;
    if(normal.norm2()<.5f)return;
    V surface=g.pos(u,j)-normal*(result.distance*g.dx);
    uchar4 paint;
    if(!flux::verify_root(g,m,alpha,surface,normal,1.f,result.weight,o,paint))return;
    g.cells[i]={result.distance*g.dx,paint};
}
void apply(Grid& g,Maps m,int& n,Gpu<int>& index,Gpu<int>& keys,Gpu<Cell>& cells,Data& data,
           MomentOptions o,Record& rec,Timer& t){
    require(m.rgb&&m.z&&m.conf,"Sphere continuation requires source photographs and depths");
    require(n>0&&n<350000,"Sphere continuation requires a bounded volume");
    Gpu<int> box(vector<int>{g.nx,g.ny,g.nz,-1,-1,-1});
    bounds<<<n,BS>>>(g,box.p);
    int d[6];box.download(d);
    require(d[3]>=d[0]&&d[4]>=d[1]&&d[5]>=d[2],"No near-surface cells");
    Pyramid grid{};
    grid.first={d[0]-3,d[1]-3,d[2]-3};
    grid.step=o.sphere_step;grid.levels=o.sphere_levels;
    int nx=(d[3]-d[0]+7)*(8/grid.step),ny=(d[4]-d[1]+7)*(8/grid.step),nz=(d[5]-d[2]+7)*(8/grid.step);
    require(double(nx)*ny*nz<52000000.,"Large sphere grid. Raise sphere-step or voxel size");
    Gpu<Sum> layer[4],temp;
    for(int j=0;j<grid.levels;++j){
        Bins a{nx,ny,nz,nullptr};
        layer[j].resize(a.size());
        a.data=layer[j].p;
        grid.layers[j]=a;
        if(!j){
            layer[j].zero();
            if(grid.step==4)roots<4><<<n,256>>>(g,grid);
            else roots<2><<<n,512>>>(g,grid);
        }else collapse<<<ceildiv(a.size(),128),128>>>(grid.layers[j-1],a);
        nx=ceildiv(nx,2);ny=ceildiv(ny,2);nz=ceildiv(nz,2);
    }
    for(int j=0;j<grid.levels;++j){
        Bins& a=grid.layers[j];
        temp.resize(a.size());
        for(int k=0;k<3;++k){
            convolve<<<ceildiv(a.size(),256),256>>>(a,temp.p,k);
            std::swap(layer[j].p,temp.p);a.data=layer[j].p;
        }
        temp.clear();
    }
    rec.metric("sphere_lattice_nodes",grid.layers[0].size());rec.stage("sphere_integrals",t);
    for(int j=0;j<o.sphere_grow;++j){
        Grid next=g;
        Gpu<int> active(g.count()+1),newkeys;
        active.zero();next.index=active.p;
        flux::enlarge<<<ceildiv(g.count(),256),256>>>(g,active.p,g.count());
        int nb=compact_blocks(next,active,newkeys);
        require(nb<350000,"Expand fewer bricks in sphere continuation");
        Gpu<Cell> result(size_t(nb)*BS);next.cells=result.p;
        flux::copy<<<nb,BS>>>(g,next);
        caps::replace(index,active);caps::replace(keys,newkeys);caps::replace(cells,result);
        n=nb;g=next;
    }
    extend<<<n,BS>>>(g,grid,m,data.alpha.p,o);
    sync_gpu();rec.metric("sphere_visited_bricks",n);rec.stage("sphere_reconstruct",t);
}
}
