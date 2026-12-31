// A screened interpolation of local tangent *functions*, not scalar samples.
// Each node stores n.(p-centre)+h, support w and the moment of the source
// displacement. Both the constant and first moment must be rebased whenever
// a function travels to a neighbouring node. The normalized prediction is
// exact for a plane with consistent samples, even at an asymmetric boundary.
namespace affine {
struct alignas(16) Jet { V n;float h;V shift;float w; };
struct alignas(16) Anchor { V n;float h; };
__device__ inline void add(Jet& a,Jet b,V r,float w){
    a.n=a.n+b.n*w;
    a.h+=(b.h-b.n.dot(r))*w;
    a.shift=a.shift+(b.shift+r*b.w)*w;
    a.w+=b.w*w;
}
__device__ inline int coord(int x,int y,int z){return (x&3)+((y&3)<<2)+((z&3)<<4);}
__device__ inline int adjacent(Grid g,int k,int b,int x,int y,int z){
    if(unsigned(x|y|z)>=4){
        b=g.index[k+(x>>2)+(y>>2)*g.nx+(z>>2)*g.nx*g.ny];
        if(b<0)return -1;
    }
    return b*64+coord(x,y,z);
}
__global__ void restrict_field(Grid g,Jet* init,Anchor* data,uchar4* rgb,MomentOptions o){
    int b=blockIdx.x,j=threadIdx.x,i=b*64+j;
    int x=(j&3)*2,y=((j>>2)&3)*2,z=(j>>4)*2;
    float d[8],w=0,trust=0,sum=0;V dx{},color{};
    int ok=0;
    #pragma unroll
    for(int u=0;u<8;++u){
        int a=u&1,c=(u>>1)&1,f=u>>2;
        Cell q=g.cells[b*BS+local(x+a,y+c,z+f)];
        d[u]=0;
        if(q.tsdf==missing)continue;
        ok|=1<<u;
        w+=1;
        d[u]=q.tsdf/g.dx;sum+=d[u];
        trust+=q.rgb.w>0?.6f+.4f*sat(q.rgb.w*.035f):o.affine_soft;
        dx=dx+V{a-.5f,c-.5f,f-.5f};
        color=color+unpack(q.rgb);
    }
    float inv=1.f/fmaxf(1.f,w);
    uchar4 col=pack(color*inv);
    col.w=int(w);rgb[i]=col;
    init[i]=Jet{};data[i]=Anchor{};
    if(w<3)return;
    float normal[3];
    int pairs=0;
    #pragma unroll
    for(int a=0;a<3;++a){
        int step=1<<a;
        float grad=0;int count=0;
        #pragma unroll
        for(int u=0;u<8;++u)if(!(u&step)&&(ok&(ok>>step)&(1<<u))){
            grad+=d[u+step]-d[u];count++;
        }
        normal[a]=grad/max(1,count);
        pairs+=count;
    }
    V axis{normal[0],normal[1],normal[2]};
    float length=axis.norm();
    if(length<.17f||length>2.8f)return;
    float scale=1.f/length;
    V n=axis*scale;
    float h=(sum*scale-n.dot(dx))*inv;
    float ss=0;
    #pragma unroll
    for(int u=0;u<8;++u)if(ok&(1<<u)){
        V p{(u&1)-.5f,((u>>1)&1)-.5f,(u>>2)-.5f};
        ss+=sq(h+n.dot(p)-d[u]*scale);
    }
    float smooth=1.f/(1.f+ss*inv*8.f+1.2f*sq(length-1.f));
    float quality=.125f*trust*sat(pairs*(1.f/6))*smooth;
    float weight=quality/(1.f+sq(.55f*h));
    init[i]={n*weight,h*weight,V{},weight};
    data[i]={n*weight,h*weight};
}
__global__ void diffuse(Grid g,Jet* field,const Anchor* src,int phase,int count,MomentOptions o){
    int at=blockIdx.x*blockDim.x+threadIdx.x,b=at>>5;
    if(b>=count)return;
    int k=g.keys[b],l=at&31;
    int y=(l>>1)&3,z=l>>3,x=2*(l&1)+((y+z+phase)&1);
    int i=b*64+coord(x,y,z);
    Jet old=field[i];
    Anchor a=src[i];
    float weight=a.n.norm();
    float inv=1.f/(6.f+o.affine_loss+o.affine_pin*weight);
    Jet q{a.n*o.affine_pin,a.h*o.affine_pin,V{},o.affine_pin*weight};
    #pragma unroll
    for(int t=0;t<6;++t){
        int sign=t&1?1:-1;
        int u=t<2?sign:0,v=(t==2||t==3)?sign:0,w=t>=4?sign:0;
        int m=adjacent(g,k,b,x+u,y+v,z+w);
        if(m>=0)add(q,field[m],V{2.f*u,2.f*v,2.f*w},1.f);
    }
    float p=o.affine_sor*inv,r=1.f-o.affine_sor;
    field[i]={q.n*p+old.n*r,q.h*p+old.h*r,q.shift*p+old.shift*r,q.w*p+old.w*r};
}
__device__ inline int full(int a,int b,int c){return 43+a+b*6+c*36;}
__global__ void insert(Grid g,const Jet* data,const uchar4* colors,MomentOptions o){
    __shared__ Jet nodes[216];
    __shared__ uchar4 cols[216];
    int i=threadIdx.x,b=blockIdx.x,k=g.keys[b];
    if(i<216){
        int at=adjacent(g,k,b,i%6-1,(i/6)%6-1,i/36-1);
        nodes[i]=at<0?Jet{}:data[at];cols[i]=at<0?uchar4{}:colors[at];
    }
    __syncthreads();
    int id=b*BS+i;
    Cell cell=g.cells[id];
    bool valid=cell.tsdf!=missing;
    if(valid&&o.affine_mix<=0&&cell.rgb.w)return;
    int x=i&7,y=(i>>3)&7,z=i>>6;
    int a=(x-1)>>1,c=(y-1)>>1,f=(z-1)>>1;
    V off{2*a+.5f-x,2*c+.5f-y,2*f+.5f-z};
    Jet q{};
    V color{};float cw=0,second=0;
    #pragma unroll
    for(int u=0;u<8;++u){
        int h=u&1,j=(u>>1)&1,l=u>>2;
        int m=full(a+h,c+j,f+l);
        Jet s=nodes[m];
        if(s.w<.0001f)continue;
        V r=off+V{h*2.f,j*2.f,l*2.f};
        float weight=(2.f-fabsf(r.x))*(2.f-fabsf(r.y))*(2.f-fabsf(r.z))*.125f;
        float d=s.h-s.n.dot(r);
        second+=d*d*weight/s.w;
        add(q,s,r,weight);
        if(!valid){
            uchar4 rgb=cols[m];
            float w=rgb.w*weight;
            cw+=w;color=color+unpack(rgb)*w;
        }
    }
    if(q.w<.0001f)return;
    float iw=1.f/q.w;
    float coherence=q.n.norm()*iw;
    if(coherence<o.affine_align)return;
    float h=q.h*iw;
    V n=q.n*(iw/coherence);
    V center=q.shift*iw;
    float d=h/fmaxf(.45f,coherence);
    if(fabsf(d)>2.92f)return;
    float tangent=fmaxf(0.f,center.norm2()-sq(n.dot(center)));
    float spread=fmaxf(0.f,second*iw-h*h);
    float merit=q.w*sq(coherence)/(1.f+sq(tangent/sq(o.affine_span))+sq(spread/sq(o.affine_band)));
    if(valid){
        float blend=cell.rgb.w?o.affine_mix:1.f;
        float delta=d-cell.tsdf/g.dx;
        float weight=blend*sat(merit*3.f)/((1.f+sq(delta/o.affine_band))*(1.f+.02f*cell.rgb.w));
        cell.tsdf+=g.dx*delta*weight;
    }else{
        if(merit<o.affine_min)return;
        cell.tsdf=d*g.dx;
        if(cw<=0.f){
            // Color is ancillary. Use the nearest active brick sample if
            // there is no color in the interpolation stencil.
            float best=1.e6f;
            for(int h=0;h<216;h++){
                uchar4 rgb=cols[h];
                if(!rgb.w)continue;
                float dist=sq((h%6-1)*2.f+.5f-x)+sq(((h/6)%6-1)*2.f+.5f-y)+sq((h/36-1)*2.f+.5f-z);
                if(dist<best){color=unpack(rgb);cw=1;best=dist;}
            }
        }
        cell.rgb=pack(cw>0?color*(1.f/cw):V{137,137,137});cell.rgb.w=0;
    }
    g.cells[id]=cell;
}
void apply(Grid g,int n,MomentOptions o,Record& rec){
    Timer t;
    Gpu<Jet> field(size_t(n)*64);
    Gpu<Anchor> anchor(field.n);
    Gpu<uchar4> rgb(field.n);
    restrict_field<<<n,64>>>(g,field.p,anchor.p,rgb.p,o);
    for(int i=0;i<o.affine;++i)for(int phase=0;phase<2;++phase){
        diffuse<<<ceildiv(32*n,128),128>>>(g,field.p,anchor.p,phase,n,o);
    }
    anchor.clear();
    insert<<<n,BS>>>(g,field.p,rgb.p,o);
    rec.stage("affine_extension",t);
}
}
