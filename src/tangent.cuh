// Edge-based normal displacement. The average of the tangent normals at
// both ends of a chord is perpendicular to that chord on a sphere. Keeping
// this symmetric residual avoids the first-order shrinkage of averaging
// vertex positions. No connectivity changes and no jumps between sheets.
namespace tangent {
constexpr float unit=8192.f;
__device__ void add(int4* out,V n){
    atomicAdd(&out->x,__float2int_rn(unit*n.x));
    atomicAdd(&out->y,__float2int_rn(unit*n.y));
    atomicAdd(&out->z,__float2int_rn(unit*n.z));
}
__global__ void cross_products(int n,const Vertex* verts,const Face* faces,int4* sum,float inv){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto f=faces[i];
    V p=verts[f.a].p;
    V normal=(verts[f.b].p-p).cross(verts[f.c].p-p)*(inv*inv);
    normal=normal*rsqrtf(fmaxf(1.f,normal.norm2()));
    add(sum+f.a,normal);add(sum+f.b,normal);add(sum+f.c,normal);
}
__global__ void normalize(int n,const int4* sum,V* normals){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto a=sum[i];
    V v{float(a.x),float(a.y),float(a.z)};
    normals[i]=v*rsqrtf(fmaxf(1.f,v.norm2()));
}
__device__ void edge(V x,V n,V m,float area,float inv_sigma,int2* a,int2* b){
    float cosine=n.dot(m);
    if(cosine<=.35f)return;
    float displacement=(n+m).dot(x)/(1.f+cosine);
    float error=displacement*inv_sigma;
    float w=area*cosine*cosine/(1.f+error*error*error*error+.25f*x.norm2());
    int d=__float2int_rn(unit*w*fminf(.75f,fmaxf(-.75f,displacement)));
    int c=__float2int_rn(unit*w);
    atomicAdd(&a->x,d);atomicAdd(&b->x,-d);
    atomicAdd(&a->y,c);atomicAdd(&b->y,c);
}
__global__ void residual(int n,const Vertex* verts,const Face* faces,const V* normals,int2* stats,float inv,float inv_sigma){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Face f=faces[i];
    V a=verts[f.a].p,b=verts[f.b].p,c=verts[f.c].p;
    V u=normals[f.a],v=normals[f.b],w=normals[f.c];
    V x=(b-a)*inv,y=(c-b)*inv,z=(a-c)*inv;
    float area=fminf(1.f,x.cross(y).norm());
    edge(x,u,v,area,inv_sigma,stats+f.a,stats+f.b);
    edge(y,v,w,area,inv_sigma,stats+f.b,stats+f.c);
    edge(z,w,u,area,inv_sigma,stats+f.c,stats+f.a);
}
__global__ void correct(int n,Vertex* vertices,const V* normals,const int2* stats,float step){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int2 k=stats[i];
    if(k.y>0)vertices[i].p=vertices[i].p+normals[i]*(step*k.x/(k.y+.25f*unit));
}
void filter(Gpu<Vertex>& v,Gpu<Face>& f,const Options& o){
    Gpu<int4> area(v.n);
    Gpu<int2> stats(v.n);
    Gpu<V> normals(v.n);
    float h=o.voxel*std::max(1.f,o.cluster);
    for(int i=0;i<o.tangent_passes;++i){
        area.zero();stats.zero();
        cross_products<<<ceildiv(f.n,256),256>>>(f.n,v.p,f.p,area.p,1.f/h);
        normalize<<<ceildiv(v.n,256),256>>>(v.n,area.p,normals.p);
        residual<<<ceildiv(f.n,256),256>>>(f.n,v.p,f.p,normals.p,stats.p,1.f/h,1.f/o.tangent_sigma);
        correct<<<ceildiv(v.n,256),256>>>(v.n,v.p,normals.p,stats.p,h*o.tangent_blend);
    }
}
}
