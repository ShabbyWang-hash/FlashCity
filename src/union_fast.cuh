// Integer IDs decrease strictly towards the root. A preliminary pass
// hooks most vertices to a lower neighbor, without any root contention.
// A failed union can only occur after that root has acquired a parent.
// Relaxed atomic loads avoid a read-modify-write on highly shared roots.
namespace quickunion {
__global__ void start(int n,const Face* f,int* p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto t=f[i];int root=min(t.a,min(t.b,t.c));
    if(t.a!=root)atomicMin(p+t.a,root);
    if(t.b!=root)atomicMin(p+t.b,root);
    if(t.c!=root)atomicMin(p+t.c,root);
}
__device__ inline int read(int* p){
    return cuda::atomic_ref<int,cuda::thread_scope_device>(*p).load(cuda::memory_order_relaxed);
}
__device__ int find(int* p,int id){
    for(;;){
        int a=read(p+id);
        if(id==a)return a;
        int b=read(p+a);
        if(b==a)return a;
        atomicMin(p+id,b);
        id=b;
    }
}
__device__ int join(int* p,int a,int b){
    while(a!=b){
        int lo=min(a,b),hi=max(a,b);
        int prior=atomicCAS(p+hi,hi,lo);
        if(prior==hi)return lo;
        a=find(p,lo);b=find(p,prior);
    }
    return a;
}
__global__ void connect(int n,const Face* f,int* p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto t=f[i];
    int a=find(p,t.a),b=find(p,t.b),c=find(p,t.c);
    a=join(p,a,b);join(p,a,c);
}
__global__ void count(int n,const int* p,int* root,int* counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned mask=__ballot_sync(0xffffffff,i<n);
    if(i>=n)return;
    int a=p[i];
    while(p[a]!=a)a=p[a];
    root[i]=a;
    unsigned group=__match_any_sync(mask,a);
    if((i&31)==__ffs(group)-1)atomicAdd(counts+a,__popc(group));
}
}
