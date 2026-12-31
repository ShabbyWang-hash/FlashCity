#include "mesh.cuh"
#include <cuda/atomic>
#include <cub/device/device_scan.cuh>

namespace {
__global__ void identity(int n,int* parent) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)parent[i]=i;
}
__device__ int find(int *p,int i) {
    for(;;){
        int prev=atomicAdd(p+i,0);
        if(prev==i)return i;
        int next=atomicAdd(p+prev,0);
        if(next==prev)return prev;
        atomicMin(p+i,next);i=next;
    }
}
__device__ void unite(int* p,int a,int b) {
    for(;;){
        a=find(p,a);b=find(p,b);
        if(a==b)return;
        int lo=min(a,b),hi=max(a,b);
        if(atomicCAS(p+hi,hi,lo)==hi)return;
    }
}
__global__ void connect(int n,const Face* f,int* p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Face t=f[i];
    unite(p,t.a,t.b);unite(p,t.a,t.c);
}
__global__ void roots(int n,int* p,int* counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int v=find(p,i);atomicMin(p+i,v);
    atomicAdd(counts+v,1);
}
__global__ void select_vertices(int n,const int* p,const int* counts,int minimum,int* keep) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)keep[i]=counts[p[i]]>=minimum;
}
__global__ void select_faces(int n,const Face* f,const int* keep,int* selected) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)selected[i]=keep[f[i].a];
}
__global__ void move_vertices(int n,const Vertex* v,const int* offsets,Vertex* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(offsets[i+1]!=offsets[i])out[offsets[i]]=v[i];
}
__global__ void move_faces(int n,const Face* f,const int* offsets,const int* v,Face* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(offsets[i+1]!=offsets[i]){
        Face t=f[i];out[offsets[i]]={v[t.a],v[t.b],v[t.c]};
    }
}
int prefix(Gpu<int>& mask){
    size_t nb=0;int n=mask.n;
    GPU(cub::DeviceScan::ExclusiveSum(nullptr,nb,mask.p,mask.p,n));
    Gpu<unsigned char> tmp(nb);
    GPU(cub::DeviceScan::ExclusiveSum(tmp.p,nb,mask.p,mask.p,n));
    return mask.at(n-1);
}
#include "union_fast.cuh"
void components(Gpu<Vertex>& v,Gpu<Face>& f,int minimum,bool fast){
    int nv=v.n,nf=f.n;
    Gpu<int> parent(nv),counts(nv),vo(nv+1),fo(nf+1);
    counts.zero();vo.zero();fo.zero();
    identity<<<ceildiv(nv,256),256>>>(nv,parent.p);
    if(fast){
        quickunion::start<<<ceildiv(nf,256),256>>>(nf,f.p,parent.p);
        quickunion::connect<<<ceildiv(nf,256),256>>>(nf,f.p,parent.p);
        quickunion::count<<<ceildiv(nv,256),256>>>(nv,parent.p,vo.p,counts.p);
        select_vertices<<<ceildiv(nv,256),256>>>(nv,vo.p,counts.p,minimum,vo.p);
    }else{
        connect<<<ceildiv(nf,256),256>>>(nf,f.p,parent.p);
        roots<<<ceildiv(nv,256),256>>>(nv,parent.p,counts.p);
        select_vertices<<<ceildiv(nv,256),256>>>(nv,parent.p,counts.p,minimum,vo.p);
    }
    select_faces<<<ceildiv(nf,256),256>>>(nf,f.p,vo.p,fo.p);
    int mv=prefix(vo),mf=prefix(fo);
    require(mv>0&&mf>0,"No component meets --min-component");
    Gpu<Vertex> vertices(mv);
    Gpu<Face> faces(mf);
    move_vertices<<<ceildiv(nv,256),256>>>(nv,v.p,vo.p,vertices.p);
    move_faces<<<ceildiv(nf,256),256>>>(nf,f.p,fo.p,vo.p,faces.p);
    std::swap(v.p,vertices.p);std::swap(v.n,vertices.n);
    std::swap(f.p,faces.p);std::swap(f.n,faces.n);
}

// Fixed-point accumulation makes smoothing independent of warp scheduling.
// Each MC edge has at most four incident cubes and five triangles per cube.
__device__ void accumulate(int4* sum,V r,float scale) {
    atomicAdd(&sum->x,__float2int_rn(r.x*scale));
    atomicAdd(&sum->y,__float2int_rn(r.y*scale));
    atomicAdd(&sum->z,__float2int_rn(r.z*scale));
    atomicAdd(&sum->w,2);
}
__global__ void laplacian(int n,const Vertex* verts,const Face* faces,int4* sums,float scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Face f=faces[i];
    V a=verts[f.a].p,b=verts[f.b].p,c=verts[f.c].p;
    accumulate(sums+f.a,(b-a)+(c-a),scale);
    accumulate(sums+f.b,(a-b)+(c-b),scale);
    accumulate(sums+f.c,(a-c)+(b-c),scale);
}
__global__ void update(int n,Vertex* verts,const int4* sums,float amount){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int4 t=sums[i];
    if(t.w)verts[i].p=verts[i].p+V{float(t.x),float(t.y),float(t.z)}*(amount/t.w);
}
}
#include "fan_guard.hpp"
#include "reduce.cuh"
#include "tangent.cuh"
#include "chords.cuh"
void refine_mesh(Gpu<Vertex>& v,Gpu<Face>& f,const Options& o,Record& rec){
    Timer t;
    if(o.min_component>1){
        rec.metric("unfiltered_vertices",v.n);
        rec.metric("unfiltered_faces",f.n);
        components(v,f,o.min_component,o.fast_union);
        rec.stage("components",t);
    }
    if(o.relax){
        Gpu<int4> sums(v.n);
        float scale=32768.f/o.voxel;
        for(int k=0;k<std::abs(o.relax)*(o.relax<0?2:1);++k){
            sums.zero();
            laplacian<<<ceildiv(f.n,256),256>>>(f.n,v.p,f.p,sums.p,scale);
            float amount=o.relax>0?.48f:((k&1)?-.64f:.60f);
            update<<<ceildiv(v.n,256),256>>>(v.n,v.p,sums.p,amount/scale);
        }
        rec.stage("mesh_relax",t);
    }
    if(o.cluster){
        rec.metric("precluster_vertices",v.n);
        rec.metric("precluster_faces",f.n);
        simplify(v,f,o);
        rec.stage("cluster",t);
    }
    if(o.tangent_passes){
        tangent::filter(v,f,o);
        rec.stage("tangent",t);
    }
    if(o.guide){
        chords::smooth(v,f,o,rec);
        rec.stage("guide",t);
    }
}
