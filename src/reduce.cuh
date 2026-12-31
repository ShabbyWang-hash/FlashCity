// Grid clustering with connected subgroups and regularized plane quadrics.
// Only vertices linked by existing edges inside the same spatial cell can
// merge. Separate sides of a thin wall are not simply welded by proximity.
// Fixed-point moments and minimum-index ownership make all decisions stable.
namespace {
struct Summary {
    int x,y,z,r,g,b,n;
    int xx,xy,xz,yy,yz,zz,bx,by,bz;
};
constexpr float CENTER_SCALE=65536.f, PLANE_SCALE=4096.f;
__device__ V cell(V p,float inv){
    return {floorf(p.x*inv),floorf(p.y*inv),floorf(p.z*inv)};
}
__device__ V midpoint(V p,float inv){return cell(p,inv)+V{.5f,.5f,.5f};}
__global__ void local_edges(const Vertex* v,const Face* f,int n,int* parent,float inv){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Face p=f[i];
    V a=cell(v[p.a].p,inv),b=cell(v[p.b].p,inv),c=cell(v[p.c].p,inv);
    if((a-b).norm2()==0.f)unite(parent,p.a,p.b);
    if((a-c).norm2()==0.f)unite(parent,p.a,p.c);
    if((b-c).norm2()==0.f)unite(parent,p.b,p.c);
}
__global__ void centers(const Vertex* v,int n,int* parent,float inv,Summary* groups){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int root=find(parent,i);
    atomicMin(parent+i,root);
    Vertex d=v[i];
    V u=d.p*inv-midpoint(d.p,inv);
    auto& g=groups[root];
    atomicAdd(&g.x,__float2int_rn(u.x*CENTER_SCALE));
    atomicAdd(&g.y,__float2int_rn(u.y*CENTER_SCALE));
    atomicAdd(&g.z,__float2int_rn(u.z*CENTER_SCALE));
    atomicAdd(&g.r,unsigned(d.r));atomicAdd(&g.g,unsigned(d.g));atomicAdd(&g.b,unsigned(d.b));
    atomicAdd(&g.n,1);
}
__device__ void add_face(Summary& g,V point,V normal,float area,float inv){
    float h=(point*inv-midpoint(point,inv)).dot(normal);
    V w=normal*(area*PLANE_SCALE);
    atomicAdd(&g.xx,__float2int_rn(w.x*normal.x));
    atomicAdd(&g.xy,__float2int_rn(w.x*normal.y));
    atomicAdd(&g.xz,__float2int_rn(w.x*normal.z));
    atomicAdd(&g.yy,__float2int_rn(w.y*normal.y));
    atomicAdd(&g.yz,__float2int_rn(w.y*normal.z));
    atomicAdd(&g.zz,__float2int_rn(w.z*normal.z));
    atomicAdd(&g.bx,__float2int_rn(w.x*h));
    atomicAdd(&g.by,__float2int_rn(w.y*h));
    atomicAdd(&g.bz,__float2int_rn(w.z*h));
}
__global__ void planes(const Vertex* v,Face* f,int n,const int* parent,float inv,float voxel,Summary* groups,bool quadric,bool mutate){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Face t=f[i],out{parent[t.a],parent[t.b],parent[t.c]};
    if(mutate)f[i]=out;
    if(!quadric)return;
    V a=v[t.a].p,b=v[t.b].p,c=v[t.c].p;
    V cross=(b-a).cross(c-a);
    float norm=cross.norm();
    if(norm<1.e-8f*voxel*voxel)return;
    V normal=cross*(1.f/norm);
    float area=fminf(1.f,norm/(voxel*voxel));
    add_face(groups[out.a],a,normal,area,inv);
    add_face(groups[out.b],b,normal,area,inv);
    add_face(groups[out.c],c,normal,area,inv);
}
__global__ void represent(Vertex* v,int n,float inv,const Summary* groups,float damping){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || groups[i].n<=1)return;
    Summary g=groups[i];
    V mean=V{float(g.x),float(g.y),float(g.z)}*(1.f/(g.n*CENTER_SCALE));
    V p=mean;
    if(damping>0){
        float reg=fmaxf(float(g.n),damping*(g.xx+g.yy+g.zz));
        V a={g.xx+reg,float(g.xy),float(g.xz)};
        V b={float(g.xy),g.yy+reg,float(g.yz)};
        V c={float(g.xz),float(g.yz),g.zz+reg};
        V rhs=V{float(g.bx),float(g.by),float(g.bz)}+mean*reg;
        V ab=a.cross(b),bc=b.cross(c),ca=c.cross(a);
        float determinant=a.dot(bc);
        if(determinant>0.f){
            V solution=V{bc.dot(rhs),ca.dot(rhs),ab.dot(rhs)}*(1.f/determinant);
            V delta=solution-mean;
            float bound=fminf(1.f,.36f/fmaxf(1.e-8f,delta.norm()));
            p=mean+delta*bound;
            p={fmaxf(-.5f,fminf(.5f,p.x)),fmaxf(-.5f,fminf(.5f,p.y)),fmaxf(-.5f,fminf(.5f,p.z))};
        }
    }
    V pos=(midpoint(v[i].p,inv)+p)*(1.f/inv);
    v[i]={pos,static_cast<unsigned char>((g.r+g.n/2)/g.n),static_cast<unsigned char>((g.g+g.n/2)/g.n),
        static_cast<unsigned char>((g.b+g.n/2)/g.n),0};
}
__device__ Face ordered(Face f){
    int a=min(f.a,min(f.b,f.c)),c=max(f.a,max(f.b,f.c));
    return {a,f.a^f.b^f.c^a^c,c};
}
// A collapse can create zero-area or duplicate triangles. Assign exactly
// one surviving representative per unordered vertex triple, even in the
// presence of hash collisions, then remove any newly isolated vertices.
__global__ void unique_faces(const Vertex* v,const Face* f,int n,int* table,int capacity,int* slots,float step){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    slots[i]=-1;
    Face p=ordered(f[i]);
    if(p.a==p.b || p.b==p.c)return;
    V a=v[p.a].p,b=v[p.b].p,c=v[p.c].p;
    if(((b-a)*(1.f/step)).cross((c-a)*(1.f/step)).norm2()<1.e-13f)return;
    unsigned h=(unsigned(p.a)*73856093u)^(unsigned(p.b)*19349663u)^(unsigned(p.c)*83492791u);
    h%=capacity;
    for(;;){
        int old=atomicCAS(table+h,-1,i);
        if(old<0)break;
        Face t=ordered(f[old]);
        if(p.a==t.a && p.b==t.b && p.c==t.c){atomicMin(table+h,i);break;}
        h=(h+1==unsigned(capacity))?0:h+1;
    }
    slots[i]=h;
}
__global__ void used_faces(const Face* f,int n,const int* table,int* mask,int* keep){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int id=mask[i];
    bool yes=id>=0 && table[id]==i;
    mask[i]=yes;
    if(yes){
        Face t=f[i];
        atomicExch(keep+t.a,1);atomicExch(keep+t.b,1);atomicExch(keep+t.c,1);
    }
}
#include "fan_guard.cuh"
void simplify(Gpu<Vertex>& v,Gpu<Face>& f,const Options& o){
    int nv=v.n,nf=f.n;
    float inv=1.f/(o.cluster*o.voxel);
    Gpu<int> vo(nv+1),fo(nf+1);
    vo.zero();fo.zero();
    {
        Gpu<int> parent(nv);
        Gpu<Summary> q(nv);
        q.zero();
        identity<<<ceildiv(nv,256),256>>>(nv,parent.p);
        local_edges<<<ceildiv(nf,256),256>>>(v.p,f.p,nf,parent.p,inv);
        centers<<<ceildiv(nv,256),256>>>(v.p,nv,parent.p,inv,q.p);
        planes<<<ceildiv(nf,256),256>>>(v.p,f.p,nf,parent.p,inv,o.voxel,q.p,o.quadric>0,o.fan_keep<0);
        if(o.fan_keep>=0)guarded::contract(v,f,parent,q,inv,o,vo.p,fo.p);
        else represent<<<ceildiv(nv,256),256>>>(v.p,nv,inv,q.p,o.quadric);
        GPU(cudaGetLastError());
    }
    if(o.fan_keep<0){
        require(nf<INT_MAX/2,"Mesh exceeds simplification capacity");
        Gpu<int> owners(2*nf+1);
        GPU(cudaMemset(owners.p,255,owners.size()));
        unique_faces<<<ceildiv(nf,256),256>>>(v.p,f.p,nf,owners.p,owners.n,fo.p,o.voxel);
        used_faces<<<ceildiv(nf,256),256>>>(f.p,nf,owners.p,fo.p,vo.p);
        GPU(cudaGetLastError());
    }
    int mv=prefix(vo),mf=prefix(fo);
    require(mv>0 && mf>0,"No faces after simplification");
    Gpu<Vertex> vertices(mv);
    Gpu<Face> faces(mf);
    move_vertices<<<ceildiv(nv,256),256>>>(nv,v.p,vo.p,vertices.p);
    move_faces<<<ceildiv(nf,256),256>>>(nf,f.p,fo.p,vo.p,faces.p);
    std::swap(v.p,vertices.p);std::swap(v.n,vertices.n);
    std::swap(f.p,faces.p);std::swap(f.n,faces.n);
}
}
