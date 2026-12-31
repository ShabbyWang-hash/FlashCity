// Normalized, screened harmonic extension on the sparse signed field.
// For each of distance times support and support, solve a six-neighbor
// graph system. A reaction term limits influence across unobserved space.
// Brick coloring keeps the face halos immutable within a kernel. The
// second coloring updates all interior lattice sites from shared memory.
namespace harmonic {
__device__ inline int box(int x,int y,int z){return 111+x+10*y+100*z;}
__device__ inline float limited(float s,float range){return fmaxf(-range,fminf(s,range));}
__device__ inline float2 given(Cell c,float inv,MomentOptions o){
    if(c.tsdf==missing)return {};
    return {limited(c.tsdf*inv,o.clip),1.f};
}
__global__ void prepare(Grid g,float2* field,uchar4* average,MomentOptions o){
    int b=blockIdx.x,j=threadIdx.x,at=b*BS+j;
    Cell c=g.cells[at];
    float2 a=given(c,1.f/g.dx,o);
    field[at]=a;
    V col=a.y>0?unpack(c.rgb):V{};
    float m=patches::reduce_warp(a.y);
    col=patches::reduce_warp(col);
    __shared__ float4 tile[16];
    if(!(j&31))tile[j>>5]={col.x,col.y,col.z,m};
    __syncthreads();
    if(!j){
        V v{};float w=0;
        #pragma unroll
        for(int k=0;k<16;++k){
            float4 d=tile[k];v=v+V{d.x,d.y,d.z};w+=d.w;
        }
        uchar4 q=pack(v*(1.f/fmaxf(1.f,w)));
        q.w=byte(w);average[b]=q;
    }
}
__device__ inline float2 border(Grid g,const float2* field,int b,int k,int x,int y,int z){
    int j=neighbour(g,k,b,x,y,z);
    return j<0?float2{}:field[j];
}
__device__ inline float2 add(float2 a,float2 b){return {a.x+b.x,a.y+b.y};}
__global__ void solve(Grid g,float2* state,int phase,MomentOptions o){
    int b=blockIdx.x,k=g.keys[b];
    int3 u=g.coord(k);
    if(((u.x+u.y+u.z)&1)!=phase)return;
    __shared__ float2 grid[1000];
    int i=threadIdx.x;
    int x=i&7,y=(i>>3)&7,z=i>>6;
    int j=box(x,y,z);
    int at=b*BS+i;
    float2 old=state[at];grid[j]=old;
    if(i<384){
        int face=i>>6,h=(face&1)?8:-1;
        int a=i&7,c=(i>>3)&7;
        int q=face<2?h:a,r=(face==2||face==3)?h:face<2?a:c,s=face>=4?h:c;
        grid[box(q,r,s)]=border(g,state,b,k,q,r,s);
    }
    Cell anchor=g.cells[at];
    float2 v=given(anchor,1.f/g.dx,o);
    float trust=anchor.rgb.w?o.share+(1.f-o.share)*sat(anchor.rgb.w*.025f):o.soft_pin;
    float scale=v.y*o.pin*trust;
    float inv=o.sor/(6.f+o.leak+scale);
    float2 target{scale*v.x,scale};
    int parity=(x+y+z)&1;
    __syncthreads();
    #pragma unroll 1
    for(int pass=0;pass<o.inner*2;++pass){
        if((pass&1)==parity){
            float2 s1=add(grid[j-1],grid[j+1]);
            float2 s2=add(grid[j-10],grid[j+10]);
            float2 s3=add(grid[j-100],grid[j+100]);
            float2 sum=add(add(s1,s2),add(s3,target));
            old={old.x*(1.f-o.sor)+inv*sum.x,old.y*(1.f-o.sor)+inv*sum.y};
            grid[j]=old;
        }
        __syncthreads();
    }
    state[at]=old;
}
__global__ void resolve(Grid g,const float2* state,const uchar4* average,MomentOptions o){
    int b=blockIdx.x,i=threadIdx.x,at=b*BS+i;
    float2 q=state[at];
    Cell v=g.cells[at];
    bool has=v.tsdf!=missing;
    if(q.y<(has?o.erode:o.coverage)){
        if(has)g.cells[at]={missing,make_uchar4(0,0,0,0)};
        return;
    }
    float d=g.dx*limited(q.x/fmaxf(.001f,q.y),o.clip);
    if(has&&v.rgb.w){
        // Optional mixing of the high-frequency measured distance.
        d+=(v.tsdf-d)*o.preserve;
    }else if(!has){
        float w=0;V rgb{};
        int x=i&7,y=(i>>3)&7,z=i>>6;
        int k=g.keys[b];
        #pragma unroll
        for(int h=0;h<8;++h){
            int dx=h&1?(x<4?-1:1):0,dy=h&2?(y<4?-1:1):0,dz=h&4?(z<4?-1:1):0;
            int near=g.index[k+dx+dy*g.nx+dz*g.nx*g.ny];if(near<0)continue;
            uchar4 c=average[near];
            float dist=sq(x-3.5f-dx*8)+sq(y-3.5f-dy*8)+sq(z-3.5f-dz*8);
            float a=c.w*sq(1.f/(5.f+dist));
            w+=a;rgb=rgb+unpack(c)*a;
        }
        v.rgb=pack(w>0?rgb*(1.f/w):V{132.f,132.f,132.f});v.rgb.w=0;
    }
    v.tsdf=d;
    g.cells[at]=v;
}
void apply(Grid g,int blocks,MomentOptions o,Record& rec){
    Timer t;
    Gpu<float2> field(size_t(blocks)*BS);
    Gpu<uchar4> average(blocks);
    prepare<<<blocks,BS>>>(g,field.p,average.p,o);
    for(int pass=0;pass<o.harmonic;++pass)
        for(int phase=0;phase<2;++phase)
            solve<<<blocks,BS>>>(g,field.p,phase,o);
    resolve<<<blocks,BS>>>(g,field.p,average.p,o);
    sync_gpu();rec.stage("extend_distance",t);
}
}
