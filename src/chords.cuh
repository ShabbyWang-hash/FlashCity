#include "chord_ops.hpp"
#include "area_bound.hpp"
// Independent smooth normal field and screened chord integration.
// Build adjacency from the raw triangle indices. Sort each star before
// summation so race order in the scatter never affects floating point math.
namespace chords {
#include "area_check.cuh"
__global__ void degree(const Face* f,int n,int* offsets){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto p=f[i];atomicAdd(offsets+p.a,2);atomicAdd(offsets+p.b,2);atomicAdd(offsets+p.c,2);
}
__device__ inline void pair(int i,int j,int k,const int* start,int* offset,int* neighbors){
    int at=start[i]+atomicAdd(offset+i,2);
    neighbors[at]=j;neighbors[at+1]=k;
}
__global__ void connect(const Face* f,int n,const int* start,int* offset,int* neighbors){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Face t=f[i];
    pair(t.a,t.b,t.c,start,offset,neighbors);
    pair(t.b,t.c,t.a,start,offset,neighbors);
    pair(t.c,t.a,t.b,start,offset,neighbors);
}
__global__ void sort_star(int n,const int* start,int* info,int* neighbors){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int l=start[i],r=start[i+1];
    for(int j=l+1;j<r;++j){
        int v=neighbors[j],k=j;
        while(k>l&&neighbors[k-1]>v){neighbors[k]=neighbors[k-1];--k;}
        neighbors[k]=v;
    }
    int last=-1,count=0;
    bool boundary=false;
    for(int j=l;j<r;){
        int a=j,b=neighbors[j++];
        while(j<r&&neighbors[j]==b)++j;
        boundary|=j-a!=2;
        if(b!=last&&b!=i)neighbors[l+count++]=b;
        last=b;
    }
    info[i]=boundary?-count:count;
}
__global__ void diffuse(int n,Graph graph,const Vertex* verts,const V* base,const V* input,V* result,Params p,int pass){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)diffuse_at(i,graph,verts,base,input,result,p,pass);
}
__global__ void project(int n,Graph graph,const Vertex* verts,const V* guide,const V* current,V* next,Params p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)project_at(i,graph,verts,guide,current,next,p);
}
__global__ void assign(int n,Vertex* dest,V* pos,bool store){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(store)dest[i].p=pos[i];
    else pos[i]=dest[i].p;
}
void smooth(Gpu<Vertex>& verts,Gpu<Face>& faces,const Options& o,Record& rec){
    float scale=1.f/(o.voxel*std::max(1.f,o.cluster));
    Params p{scale,2.f/(o.guide_angle*o.guide_angle),o.guide_pin,o.guide_arc,
             o.guide_prior,o.guide_range,o.guide_tangent,o.guide_rate,o.guide_warm};
    int nv=verts.n,nf=faces.n;
    require(nf>0 && nf<=INT_MAX/6,"Guided surface is too large");
    int gv=ceildiv(nv,128),gf=ceildiv(nf,256);
    Gpu<int> off(nv+1),degree_count(nv),indices(size_t(nf)*6);
    off.zero();degree_count.zero();
    degree<<<gf,256>>>(faces.p,nf,off.p);
    require(prefix(off)==nf*6,"Incomplete triangle count");
    connect<<<gf,256>>>(faces.p,nf,off.p,degree_count.p,indices.p);
    sort_star<<<gv,128>>>(nv,off.p,degree_count.p,indices.p);
    Graph g{off.p,degree_count.p,indices.p};
    Gpu<V> n(nv),temp(nv),out(nv);
    Gpu<int4> triangles(nv);
    for(int outer=0;outer<o.guide_rounds;++outer){
        triangles.zero();
        tangent::cross_products<<<gf,256>>>(nf,verts.p,faces.p,triangles.p,scale);
        tangent::normalize<<<gv,128>>>(nv,triangles.p,n.p);
        const V* src=n.p;
        for(int j=0;j<o.guide;++j){
            diffuse<<<gv,128>>>(nv,g,verts.p,n.p,src,temp.p,p,j);
            std::swap(temp.p,out.p);src=out.p;
        }
        assign<<<gv,128>>>(nv,verts.p,n.p,false);
        for(int j=0;j<o.guide_solve;++j){
            project<<<gv,128>>>(nv,g,verts.p,out.p,n.p,temp.p,p);
            std::swap(temp.p,n.p);
        }
        if(o.guide_area>0)restrict_motion(verts,faces,n.p,o.guide_area);
        assign<<<gv,128>>>(nv,verts.p,n.p,true);
    }
    rec.metric("guide_passes",o.guide*o.guide_rounds);
}
}
