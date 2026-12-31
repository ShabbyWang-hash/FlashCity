// Safe connected-patch reduction. Only the two oriented rings, at full
// resolution and at the coarsest proposed resolution, need checking.
// A rejection of an adjacent group can therefore never force a cascade.
namespace guarded {
struct Link { int from,to; };
struct Stats { int lost,degree,cursor,exposed; };
__device__ unsigned mix(unsigned a){
    a=(a^(a>>16))*0x7feb352du;
    a=(a^(a>>15))*0x846ca68bu;
    return a^(a>>16);
}
__global__ void faces(int n,const Face* f,const int* root,const Summary* groups,Stats* stars,unsigned* boundary){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Face t=f[i];int a=root[t.a],b=root[t.b],c=root[t.c];
    // An interior vertex sees both directions of each incident edge.
    // An open fan has distinct end indices. This prefilter is backed by
    // the explicit cyclic link test below.
    unsigned x=mix(t.a),y=mix(t.b),z=mix(t.c);
    if(groups[a].n>1)atomicXor(boundary+t.a,y^z);
    if(groups[b].n>1)atomicXor(boundary+t.b,z^x);
    if(groups[c].n>1)atomicXor(boundary+t.c,x^y);
    if(a==b)atomicAdd(&stars[a].lost,1);
    else if(a==c)atomicAdd(&stars[a].lost,1);
    else if(b==c)atomicAdd(&stars[b].lost,1);
    if(a!=b&&a!=c&&groups[a].n>1)atomicAdd(&stars[a].degree,1);
    if(b!=a&&b!=c&&groups[b].n>1)atomicAdd(&stars[b].degree,1);
    if(c!=a&&c!=b&&groups[c].n>1)atomicAdd(&stars[c].degree,1);
}
__global__ void mark_boundary(int n,const unsigned* boundary,const int* root,Stats* stars){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n&&boundary[i])atomicExch(&stars[root[i]].exposed,1);
}
__global__ void reserve(int n,const Summary* groups,const Stats* stars,int* begin,int* jobs){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Stats s=stars[i];
    if(!s.exposed&&ringcheck::disk(groups[i].n,s.lost,s.degree)){
        begin[i]=s.degree;
        jobs[1+atomicAdd(jobs,1)]=i;
    }
}
__device__ void outer(int a,int b,int c,int y,int z,const int* begin,Stats* stars,Link* links){
    if(a!=b&&a!=c&&begin[a+1]!=begin[a]){
        int slot=begin[a]+atomicAdd(&stars[a].cursor,1);
        links[slot]={y,z};
    }
}
__global__ void gather(int n,const Face* f,const int* root,const int* begin,Stats* stars,Link* links){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Face t=f[i];int a=root[t.a],b=root[t.b],c=root[t.c];
    outer(a,b,c,t.b,t.c,begin,stars,links);
    outer(b,c,a,t.c,t.a,begin,stars,links);
    outer(c,a,b,t.a,t.b,begin,stars,links);
}
__global__ void validate(int count,const int* jobs,const int* root,const int* begin,const Link* links,int* eligible){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int g=tid>>5,lane=tid&31;
    if(g>=count)return;
    int id=jobs[g+1],base=begin[id],n=begin[id+1]-base;
    unsigned mask=__ballot_sync(0xffffffff,lane<n);
    if(lane>=n)return;
    Link e=links[base+lane];
    int a=root[e.from],b=root[e.to];
    unsigned exits=__ballot_sync(mask,a!=b);
    unsigned duplicates=__match_any_sync(mask,a)&exits;
    bool repeated=a!=b&&__popc(duplicates)>1;
    if(__popc(exits)<3 || __any_sync(mask,repeated))return;
    if(__any_sync(mask,__popc(__match_any_sync(mask,e.from))!=1))return;
    int next=-1;
    for(int j=0;j<n;++j){
        if(e.to==__shfl_sync(mask,e.from,j))next=j;
    }
    if(__any_sync(mask,next<0))return;
    if(__any_sync(mask,__popc(__match_any_sync(mask,next))!=1))return;
    // Verify one cycle, even on an input with several sheets touching
    // at a vertex. Pointer doubling labels every node with its ring minimum.
    int label=lane;
    for(int step=1;step<n;step*=2){
        label=min(label,__shfl_sync(mask,label,next));
        next=__shfl_sync(mask,next,next);
    }
    if(__any_sync(mask,label!=0))return;
    if(lane==0)eligible[id]=1;
}
__global__ void geometry(int n,const Face* f,const Vertex* v,const Vertex* moved,const int* root,
                         const int* eligible,int* blocked,float keep){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Face t=f[i];
    int a=root[t.a],b=root[t.b],c=root[t.c];
    unsigned active=eligible[a]|2*eligible[b]|4*eligible[c];
    if(!active)return;
    auto bad=ringcheck::veto({v[t.a].p,v[t.b].p,v[t.c].p,moved[a].p,moved[b].p,moved[c].p,a,b,c},active,keep);
    if(bad&1)atomicExch(blocked+a,1);
    if(bad&2)atomicExch(blocked+b,1);
    if(bad&4)atomicExch(blocked+c,1);
}
__global__ void use_vertices(int n,Vertex* v,const Vertex* moved,int* root,const int* eligible,const int* blocked){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int a=root[i];
    if(!eligible[a]||blocked[a])root[i]=i;
    else if(a==i)v[i]=moved[a];
}
__global__ void use_faces(int n,Face* f,const int* root,int* keep,int* used){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Face t=f[i];
    int a=root[t.a],b=root[t.b],c=root[t.c];
    if(a!=b&&a!=c&&b!=c){
        f[i]={a,b,c};keep[i]=1;
        atomicExch(used+a,1);atomicExch(used+b,1);atomicExch(used+c,1);
    }
}
void contract(Gpu<Vertex>& v,Gpu<Face>& f,Gpu<int>& parent,Gpu<Summary>& groups,float inv,
              const Options& o,int* vo,int* fo){
    int n=v.n,m=f.n;
    require(m<INT_MAX/3,"Mesh exceeds fan storage");
    Gpu<int> eligible(n);eligible.zero();
    Gpu<Vertex> moved(n);
    GPU(cudaMemcpy(moved.p,v.p,v.size(),cudaMemcpyDeviceToDevice));
    represent<<<ceildiv(n,256),256>>>(moved.p,n,inv,groups.p,o.quadric);
    {
        Gpu<Stats> stars(n);stars.zero();
        Gpu<unsigned> boundary(n);boundary.zero();
        faces<<<ceildiv(m,256),256>>>(m,f.p,parent.p,groups.p,stars.p,boundary.p);
        mark_boundary<<<ceildiv(n,256),256>>>(n,boundary.p,parent.p,stars.p);
        Gpu<int> offsets(n+1),jobs(n+1);
        offsets.zero();GPU(cudaMemset(jobs.p,0,sizeof(int)));
        reserve<<<ceildiv(n,256),256>>>(n,groups.p,stars.p,offsets.p,jobs.p);
        groups.clear();boundary.clear();
        int total=prefix(offsets),count=jobs.at(0);
        if(count){
            Gpu<Link> raw(total);
            gather<<<ceildiv(m,256),256>>>(m,f.p,parent.p,offsets.p,stars.p,raw.p);
            validate<<<ceildiv(count,8),256>>>(count,jobs.p,parent.p,offsets.p,raw.p,eligible.p);
        }
    }
    Gpu<int> blocked(n);blocked.zero();
    geometry<<<ceildiv(m,256),256>>>(m,f.p,v.p,moved.p,parent.p,eligible.p,blocked.p,o.fan_keep);
    use_vertices<<<ceildiv(n,256),256>>>(n,v.p,moved.p,parent.p,eligible.p,blocked.p);
    use_faces<<<ceildiv(m,256),256>>>(m,f.p,parent.p,fo,vo);
    GPU(cudaGetLastError());
}
}
