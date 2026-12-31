// Dual contouring (Ju et al., 2002) on the sparse Gaussian field.
// Each reliable sign-changing lattice edge proposes one quad. A vertex
// exists only if an incident quad needs it. Missing evidence is never
// treated as either positive or negative distance.
namespace dualnet {
__device__ __forceinline__ V delta(int k){
    return {float(k&1),float(k>>1&1),float(k>>2&1)};
}
__device__ __forceinline__ int neighbor(Grid g,int b,int i,int k){
    return g.offset(b,i,k&1,k>>1&1,k>>2&1);
}
__device__ __forceinline__ int cyc(int j){return ((j<<1)&7)|(j>>2);}
__device__ bool checker(int code,int valid,int k,int j,int m){
    int maskA=(1<<k)|(1<<(k+j+m));
    int maskB=(1<<(k+j))|(1<<(k+m));
    int mask=maskA|maskB;
    return (mask&valid)==mask && ((code&mask)==maskA || (code&mask)==maskB);
}
__global__ void classify(Grid g,unsigned short* codes,int count,int corners,float threshold,int clean){
    int b=blockIdx.x,i=threadIdx.x,at=b*BS+i;
    codes[at]=0;
    if(count==8 && g.cells[at].tsdf==missing)return;
    int code=0,known=0,seen=0,support=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        int j=neighbor(g,b,i,k);
        if(j>=0){
            Cell v=g.cells[j];
            if(v.tsdf!=missing){
                known|=1<<k;
                code|=int(v.tsdf>0)<<k;
                support+=v.rgb.w;
                seen+=v.rgb.w>0;
            }
        }
        if(__popc(known)+7-k<count)return;
    }
    if(!code || code==known || seen<corners || support<64.f*threshold)return;
    // In a checkerboard the dual edge could see four incident faces.
    // Leave that connection open instead of welding two physical sheets.
    if(clean){
        #pragma unroll
        for(int bit=1;bit<8;bit*=2){
            int j=cyc(bit),m=cyc(j);
            if(checker(code,known,0,j,m)||checker(code,known,bit,j,m))return;
        }
    }
    codes[at]=code|(known<<8);
}
__global__ void quads(Grid g,const unsigned short* codes,unsigned* plan){
    int i=threadIdx.x,b=blockIdx.x,at=b*BS+i;
    int value=codes[at];
    if(!value)return;
    int code=value&255,known=value>>8;
    // The owner is the incident cell with the lowest three coordinates.
    // The high end of every owned edge is corner 7.
    if(!(known&128))return;
    int bits=0;
    #pragma unroll
    for(int a=1;a<8;a*=2){
        int m=1<<(7-a);
        if(!(known&m) || bool(code&m)==bool(code&128))continue;
        int u=cyc(a),v=cyc(u);
        int x=neighbor(g,b,i,u),y=neighbor(g,b,i,u|v),z=neighbor(g,b,i,v);
        if(x<0 || y<0 || z<0 || !codes[x] || !codes[y] || !codes[z])continue;
        atomicOr(plan+x,1u);atomicOr(plan+y,1u);atomicOr(plan+z,1u);
        bits|=a;
    }
    if(bits)atomicOr(plan+at,1u|(unsigned(bits)<<1)|(unsigned(bool(code&128))<<4));
}
__global__ void offsets(unsigned* plan,Pair* counts){
    __shared__ int tmp[BS/32];
    int i=threadIdx.x,at=blockIdx.x*BS+i;
    unsigned e=plan[at];
    int n=(e&1)+(__popc((e>>1)&7)<<11);
    int sum=scan_block(n,tmp);
    plan[at]=e|((sum-n)<<5);
    if(i==BS-1)counts[blockIdx.x]={sum&1023,sum>>10};
}
struct System {
    V r0,r1,r2,b;
    __device__ void add(V n,V x){
        r0=r0+n*n.x;r1=r1+n*n.y;r2=r2+n*n.z;b=b+n*n.dot(x);
    }
    __device__ V fit(V ref,float prior)const{
        V u=r0+V{prior,0,0},v=r1+V{0,prior,0},w=r2+V{0,0,prior};
        V a=v.cross(w),d=b+ref*prior;
        float inv=1.f/fmaxf(1.e-13f,a.dot(u));
        return (a*d.x+w.cross(u)*d.y+u.cross(v)*d.z)*inv;
    }
};
__device__ float mix1(float x,float y,float t){return x+t*(y-x);}
__device__ float mix2(float a,float b,float c,float d,float x,float y){
    return mix1(mix1(a,b,x),mix1(c,d,x),y);
}
__device__ V grad(const float* s,V p){
    return V{mix2(s[1]-s[0],s[3]-s[2],s[5]-s[4],s[7]-s[6],p.y,p.z),
             mix2(s[2]-s[0],s[3]-s[1],s[6]-s[4],s[7]-s[5],p.x,p.z),
             mix2(s[4]-s[0],s[5]-s[1],s[6]-s[2],s[7]-s[3],p.x,p.y)}.unit();
}
__device__ int id(int at,const unsigned* plan,const Pair* base){
    return base[at/BS].nv+((plan[at]>>5)&1023);
}
__device__ float interior(float x){return fmaxf(.006f,fminf(.994f,x));}
template<bool qef>
__global__ void locate(Grid g,const unsigned* plan,const unsigned short* codes,
                       const Pair* base,Vertex* out,float center,float fit,float prior){
    int at=blockIdx.x*blockDim.x+threadIdx.x,b=at/BS,i=at%BS;
    if(!(plan[at]&1))return;
    int known=codes[at]>>8;
    float s[8];
    float mass=0,mean=0;
    V pos{},color{};
    #pragma unroll
    for(int k=0;k<8;k++){
        if(known&(1<<k)){
            Cell a=g.cells[neighbor(g,b,i,k)];
            s[k]=a.tsdf/g.dx;
            float w=1.f/(.15f+fabsf(s[k]));
            mass+=w;color=color+unpack(a.rgb)*w;
            mean+=s[k];pos=pos+delta(k);
        }else s[k]=0;
    }
    if(known!=255){
        V sum{},pairs{};
        #pragma unroll
        for(int a=1;a<8;a*=2){
            #pragma unroll
            for(int p=0;p<8;p++)if(!(p&a) && (known>>p&1) && (known>>(p|a)&1)){
                sum=sum+delta(a)*(s[p|a]-s[p]);pairs=pairs+delta(a);
            }
        }
        V slope{sum.x/fmaxf(1.f,pairs.x),sum.y/fmaxf(1.f,pairs.y),sum.z/fmaxf(1.f,pairs.z)};
        float intercept=(mean-pos.dot(slope))/__popc(known);
        // Only gradients see the extrapolated corners. Zero crossings
        // below use pairs of observed field values exclusively.
        #pragma unroll
        for(int k=0;k<8;k++)if(!(known>>k&1))s[k]=intercept+slope.dot(delta(k));
    }
    V p{};
    int count=0;
    System sys{};
    #pragma unroll
    for(int a=1;a<8;a*=2){
        #pragma unroll
        for(int k=0;k<8;k++)if(!(k&a)){
            int j=k|a;
            if(!(known>>k&1) || !(known>>j&1) || (s[k]>0)==(s[j]>0))continue;
            float u=s[k]/(s[k]-s[j]);
            V x=delta(k)+delta(a)*u;
            ++count;p=p+x;
            if constexpr(qef)sys.add(grad(s,x),x);
        }
    }
    p=p*(1.f/max(1,count));
    V n=grad(s,p),shift=V{.5f,.5f,.5f}-p;
    p=p+(shift-n*n.dot(shift))*center;
    if constexpr(qef)p=p+(sys.fit(p,prior*count)-p)*fit;
    V location=g.pos(g.coord(g.keys[b]),i)+V{interior(p.x),interior(p.y),interior(p.z)}*g.dx;
    uchar4 c=pack(color*(1.f/mass));
    out[id(at,plan,base)]={location,c.x,c.y,c.z,0};
}
__global__ void connect(Grid g,const unsigned* plan,const Pair* base,const Vertex* v,Face* faces){
    int b=blockIdx.x,i=threadIdx.x,at=b*BS+i;
    unsigned q=plan[at];
    if(!(q&14))return;
    int f=base[b].nf+(q>>15);
    #pragma unroll
    for(int a=1;a<8;a*=2)if(q&(a<<1)){
        int u=cyc(a),w=cyc(u);
        int x=id(at,plan,base),z=id(neighbor(g,b,i,u|w),plan,base);
        int y=id(neighbor(g,b,i,(q&16)?u:w),plan,base);
        int t=id(neighbor(g,b,i,(q&16)?w:u),plan,base);
        if((v[x].p-v[z].p).norm2()<=(v[y].p-v[t].p).norm2()){
            faces[f++]={x,y,z};faces[f++]={x,z,t};
        }else{
            faces[f++]={x,y,t};faces[f++]={y,z,t};
        }
    }
}
void extract(Grid g,int n,Gpu<Vertex>& vertices,Gpu<Face>& faces,const Options& o,Record& rec){
    size_t nc=size_t(n)*BS;
    Gpu<unsigned short> codes(nc);
    Gpu<unsigned> plan(nc);plan.zero();
    Gpu<Pair> counts(n+1),base(n+1);counts.zero();
    classify<<<n,BS>>>(g,codes.p,o.net,o.corners,o.support,o.net_clean);
    quads<<<n,BS>>>(g,codes.p,plan.p);
    offsets<<<n,BS>>>(plan.p,counts.p);
    exclusive(counts.p,base.p,n+1);
    auto total=base.at(n);
    require(total.nv>0 && total.nf>0 && !(total.nf&1),"No supported dual quads");
    vertices.resize(total.nv);faces.resize(total.nf);
    if(o.net_fit)locate<true><<<n*BS/128,128>>>(g,plan.p,codes.p,base.p,vertices.p,o.net_center,o.net_fit,o.net_prior);
    else locate<false><<<n*BS/128,128>>>(g,plan.p,codes.p,base.p,vertices.p,o.net_center,0,0);
    connect<<<n,BS>>>(g,plan.p,base.p,vertices.p,faces.p);
    GPU(cudaGetLastError());
    rec.metric("net_vertices",total.nv);
    rec.metric("net_quads",total.nf/2);
}
}
