// Direct continuation across unresolved samples. An 8^3 brick stores a
// few sufficient statistics for the fit of n(x) = n_bar + k (x - p_bar).
// Both positions and orientations contribute, without imposing a common
// radius or depth on the scene. Each scale is constructed only from original
// oriented samples. No filled point can propagate as a new observation.
namespace caps {
struct alignas(16) Measures {
    V p; float weight;
    V n; float d2;
    V rgb; float nd;
    __device__ void point(V pos,V normal,V color,float w){
        weight+=w;
        p=p+pos*w;n=n+normal*w;rgb=rgb+color*w;
        d2+=w*pos.norm2();nd+=w*pos.dot(normal);
    }
    // Merge a normalized distribution in the frame y = factor*x + offset.
    __device__ void add(Measures r,V offset,float factor,float w){
        V q=r.p*factor+offset;
        float v=fmaxf(0.f,r.d2-r.p.norm2()),c=r.nd-r.p.dot(r.n);
        point(q,r.n,r.rgb,w);
        d2+=w*factor*factor*v;nd+=w*factor*c;
    }
    __device__ void normalize(){
        float iw=1.f/fmaxf(1.e-8f,weight);
        p=p*iw;n=n*iw;rgb=rgb*iw;
        d2*=iw;nd*=iw;
    }
};
struct Layer {
    int nx,ny,nz;
    const int* map;
    const Measures* nodes;
    __device__ int key(int x,int y,int z)const{
        if(unsigned(x)>=nx||unsigned(y)>=ny||unsigned(z)>=nz)return -1;
        int k=(z*ny+y)*nx+x;
        return map?map[k]:k;
    }
};
struct Pyramid {Layer layers[5];int depth;};
struct alignas(16) Jet {
    V n;float distance;
    float curvature,weight;
    uchar4 rgb;float coverage;
};
__device__ inline float reduction(float q){
    #pragma unroll
    for(int j=16;j;j/=2)q+=__shfl_down_sync(0xffffffff,q,j);
    return q;
}
__device__ inline V reduction(V q){return {reduction(q.x),reduction(q.y),reduction(q.z)};}
__global__ void summarize(int blocks,const int* bases,const Sample* samples,const Plane* planes,Measures* leaves){
    int b=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(b>=blocks)return;
    Measures m{};
    int lane=threadIdx.x&31;
    for(int i=bases[b]+lane;i<bases[b+1];i+=32){
        Plane f=planes[i];
        if(f.quality<=.008f)continue;
        Sample q=samples[i];
        V pos=centroid(f,q)*(1.f/B);
        float w=fminf(3.f,f.quality);
        m.point(pos,f.n,unpack(q.rgb),w);
    }
    m.p=reduction(m.p);m.n=reduction(m.n);m.weight=reduction(m.weight);
    m.d2=reduction(m.d2);m.nd=reduction(m.nd);m.rgb=reduction(m.rgb);
    if(!lane){
        m.normalize();
        m.weight=fminf(60.f,m.weight);
        leaves[b]=m;
    }
}
__global__ void coarsen(Layer a,int nx,int ny,int nz,Measures* coarse){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nx*ny*nz)return;
    int x=i%nx,y=(i/nx)%ny,z=i/(nx*ny);
    Measures m{};
    #pragma unroll 1
    for(int k=0;k<8;++k){
        int u=k&1,v=(k>>1)&1,w=k>>2;
        int j=a.key(x*2+u,y*2+v,z*2+w);
        if(j<0)continue;
        float raw=a.nodes[j].weight;
        if(raw<.01f)continue;
        m.add(a.nodes[j],V{u*.5f,v*.5f,w*.5f},.5f,.25f*raw);
    }
    m.normalize();
    m.weight=fminf(60.f,m.weight);
    coarse[i]=m;
}
// Find lattice corners supported at any scale. Only actual control points
// are allocated. An empty spatial hash entry remains unknown.
__global__ void mark(Grid g,int n,const Measures* data,int r,int* active){
    int i=blockIdx.x;
    if(i>=n||data[i].weight<.5f)return;
    int3 q=g.coord(g.keys[i]);
    int width=2*r;
    for(int j=threadIdx.x;j<width*width*width;j+=blockDim.x){
        int u=q.x+j%width-r+1,v=q.y+(j/width)%width-r+1,w=q.z+j/(width*width)-r+1;
        if(u<1||v<1||w<1||u>=g.nx-1||v>=g.ny-1||w>=g.nz-1)continue;
        int* p=active+g.key(u,v,w);
        atomicExch(p,1);
    }
}
__device__ inline Jet infer(Measures m,float step,MomentOptions o){
    m.normalize();
    float var=fmaxf(0.f,m.d2-m.p.norm2());
    float k=(m.nd-m.n.dot(m.p))/(var+.06f);
    k=o.bend*fminf(.63f,fmaxf(-.63f,k));
    // F=0 is a plane if k=0 and a sphere otherwise. The intercept enforces
    // E[F(X)]=0 over the same local normal equations.
    float F=-m.p.dot(m.n)+.5f*k*(m.p.norm2()-var);
    V grad=m.n-m.p*k;
    float r=grad.norm2();
    if(r<.05f||var<.003f)return {};
    float c=sqrtf(r);
    V n=grad*(1.f/c);
    float d=2*F/(c+sqrtf(fmaxf(.012f,r-2*k*F)));
    float leverage=(m.p-n*m.p.dot(n)).norm2()/(var+.035f);
    float stable=sat((m.n.norm()-.40f)*1.82f)*sat(m.weight/16.f);
    float w=stable*sat(var*4.f)/(1.f+leverage/(.08f+o.scale));
    if(fabsf(d)*step>2.45f || leverage>o.cap*14.f)return {};
    return {n,d*step,k/(step*c),w,pack(m.rgb),stable};
}
// Query each corner at the finest level on which there is a coherent fit.
// Units outside this routine are one brick. Site coordinates use the same
// lattice points as the fine field. No global alignment is estimated.
__global__ void solve(Grid control,int n,Pyramid pyr,Jet* field,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int3 u=control.coord(control.keys[i]);
    Jet picked{};
    for(int l=0;l<pyr.depth;++l){
        int step=1<<l;
        V target=V{float(u.x),float(u.y),float(u.z)}*(1.f/step);
        Layer a=pyr.layers[l];Measures m{};
        #pragma unroll 1
        for(int z=-2;z<=1;++z)for(int y=-2;y<=1;++y)for(int x=-2;x<=1;++x){
            int bx=rnd(target.x)+x,by=rnd(target.y)+y,bz=rnd(target.z)+z;
            int j=a.key(bx,by,bz);
            if(j<0||a.nodes[j].weight<=.001f)continue;
            Measures t=a.nodes[j];
            V offset=V{float(bx),float(by),float(bz)}-target;
            float r2=(t.p+offset).norm2();
            if(r2>5.76f)continue;
            m.add(t,offset,1.f,t.weight*sq(1.f-r2/5.76f));
        }
        if(m.weight<=.25f)continue;
        Jet e=infer(m,float(step),o);
        e.weight*=__powf(.82f,float(l));
        if(e.weight>picked.weight)picked=e;
        if(picked.weight>.42f)break;
    }
    field[i]=picked;
}
// Reject an extrapolation in established free space. Foreground silhouettes
// enter only in the explicitly enabled RGBA variant. Their unobserved
// interiors never determine the signed distance.
__global__ void veto(Grid g,int count,Maps m,const unsigned char* alpha,Jet* jets,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Jet a=jets[i];
    if(a.weight<1.e-5f)return;
    V p=g.pos(g.coord(g.keys[i]),0)-a.n*(B*g.dx*a.distance);
    float hits=0,free=0,empty=0,views=0;
    for(int j=0;j<m.n;++j){
        Camera c=m.cams[j];
        V q=c.project(p);
        if(q.z<m.zmin||q.z>m.zmax||q.x<0||q.y<0||q.x>=m.iw||q.y>=m.ih)continue;
        if((o.refine&4)&&alpha){
            int u=int(q.x),t=int(q.y);
            views+=1.f;
            if(alpha[(j*m.ih+t)*m.iw+u]<128){empty+=1.f;continue;}
        }
        V ray=c.center-p;
        float incidence=a.n.dot(ray)*rsqrtf(ray.norm2());
        if(incidence<.16f)continue;
        int t=(j*m.h+int(q.y/m.step))*m.w+int(q.x/m.step);
        float z=m.z[t];
        if(!(z>m.zmin&&z<m.zmax))continue;
        float w=incidence*sat(m.conf[t]*.85f);
        float e=(z-q.z)*incidence/(g.dx*(1.f+o.extend*2.5f));
        if(e>.9f)free+=w*sat(e-.9f);
        if(fabsf(e)<1.5f)hits+=w/(1.f+e*e);
    }
    if(o.refine&1){
        a.weight*=(1.f+hits)/(1.f+hits+2.f*free);
        if(o.refine&16)a.weight*=sat(o.weak+hits*.52f);
    }
    if(views>0)a.weight*=1.f/(1.f+sq(empty/(1.f+.05f*views)));
    jets[i]=a;
}
__global__ void activate_new(Grid orig,Grid g,int n,const Jet* jets,int* active,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int k=g.keys[i];
    Jet q=jets[i];
    if(q.weight<.45f*o.cut||fabsf(q.distance)>1.5f)return;
    int3 coord=g.coord(k);
    for(int m=0;m<8;++m){
        int dx=m&1,dy=m>>1&1,dz=m>>2;
        if(coord.x<=dx||coord.y<=dy||coord.z<=dz)continue;
        float h=q.n.dot({.5f-dx,.5f-dy,.5f-dz})+q.distance;
        if(fabsf(h)>.96f)continue;
        int parent=k-dx-dy*g.nx-dz*g.nx*g.ny;
        if(orig.index[parent]<0)atomicExch(active+parent,1);
    }
}
__global__ void reserve(Grid g,int* active){if(!threadIdx.x)active[g.keys[blockIdx.x]]=1;}
__global__ void prolong(Grid orig,Grid g,Grid control,const Jet* jets,MomentOptions o){
    __shared__ Jet anchors[8];
    __shared__ int parent;
    int i=threadIdx.x,b=blockIdx.x,k=g.keys[b];
    if(i<8){
        int j=control.index[k+(i&1)+((i>>1)&1)*g.nx+(i>>2)*g.nx*g.ny];
        anchors[i]=j>=0?jets[j]:Jet{};
        if(!i)parent=orig.index[k];
    }
    __syncthreads();
    Cell c=parent>=0?orig.cells[parent*BS+i]:Cell{missing,make_uchar4(0,0,0,0)};
    if(c.tsdf==missing||(o.refine&2)){
        V pos={(i&7)*.125f,((i>>3)&7)*.125f,(i>>6)*.125f};
        float w=0,mu=0,sqdist=0;
        V color{},normal{};
        #pragma unroll
        for(int h=0;h<8;++h){
            Jet a=anchors[h];
            V d=pos-V{float(h&1),float(h>>1&1),float(h>>2)};
            V v=V{1.f-fabsf(d.x),1.f-fabsf(d.y),1.f-fabsf(d.z)};
            float alpha=v.x*v.y*v.z*a.weight;
            float z=a.distance+a.n.dot(d)+.5f*a.curvature*(d.norm2()-sq(a.n.dot(d)));
            w+=alpha;mu+=alpha*z;sqdist+=alpha*z*z;
            color=color+unpack(a.rgb)*alpha;
            normal=normal+a.n*alpha;
        }
        if(w>=o.cut){
            float iw=1.f/w;
            mu*=iw;
            float variance=fmaxf(0.f,sqdist*iw-mu*mu);
            float align=normal.norm2()*iw*iw;
            if(align>=.40f && variance<.08f*o.extend*o.extend){
                float sd=mu*B*g.dx;
                if(c.tsdf==missing){
                    if(fabsf(mu)<.55f){
                        c.tsdf=sd;c.rgb=pack(color*iw);c.rgb.w=1;
                    }
                }else{
                    float off=(sd-c.tsdf)/g.dx;
                    float trust=sat(w*1.8f)*sat(3.f*(align-.61f))/(1.f+sq(off/o.anchor)+variance*70.f);
                    c.tsdf+=sat(o.fill*trust)*(sd-c.tsdf);
                }
            }
        }
    }
    g.cells[b*BS+i]=c;
}
template<class T>void replace(Gpu<T>& a,Gpu<T>& b){
    std::swap(a.p,b.p);std::swap(a.n,b.n);
}
void apply(Grid& g,Maps m,int& blocks,Gpu<int>& index,Gpu<int>& keys,Gpu<Cell>& cells,
           Data& data,const int* bases,const Sample* samples,const Plane* planes,MomentOptions o,
           Record& rec,Timer& t){
    require(o.extrapolate<=5&&o.cut>0&&o.cap>0&&o.extend>0&&o.scale>0&&o.anchor>0,"Invalid multiscale extension");
    Pyramid pyr{};pyr.depth=o.extrapolate;
    Gpu<Measures> levels[5];levels[0].resize(blocks);
    summarize<<<ceildiv(blocks,4),128>>>(blocks,bases,samples,planes,levels[0].p);
    pyr.layers[0]={g.nx,g.ny,g.nz,g.index,levels[0].p};
    for(int l=1;l<pyr.depth;++l){
        Layer q=pyr.layers[l-1];
        int x=ceildiv(q.nx,2),y=ceildiv(q.ny,2),z=ceildiv(q.nz,2),n=x*y*z;
        levels[l].resize(n);pyr.layers[l]={x,y,z,nullptr,levels[l].p};
        coarsen<<<ceildiv(n,128),128>>>(q,x,y,z,levels[l].p);
    }
    Grid ctrl=g;
    Gpu<int> lookup(g.count()+1),nodes;lookup.zero();ctrl.index=lookup.p;
    int reach=std::min(24,2<<(pyr.depth-1));
    mark<<<blocks,128>>>(g,blocks,levels[0].p,reach,lookup.p);
    int count=compact_blocks(ctrl,lookup,nodes);
    rec.metric("support_corners",count);rec.stage("build_scales",t);
    Gpu<Jet> jets(count);
    solve<<<ceildiv(count,128),128>>>(ctrl,count,pyr,jets.p,o);
    for(auto& level:levels)level.clear();
    rec.stage("infer_scales",t);
    if(o.refine&5){
        veto<<<ceildiv(count,128),128>>>(ctrl,count,m,data.alpha.p,jets.p,o);
        sync_gpu();rec.stage("check_scales",t);
    }
    Grid next=g;
    Gpu<int> active(g.count()+1),newkeys;active.zero();next.index=active.p;
    reserve<<<blocks,32>>>(g,active.p);
    activate_new<<<ceildiv(count,128),128>>>(g,ctrl,count,jets.p,active.p,o);
    int n=compact_blocks(next,active,newkeys);
    require(n>=blocks,"Lost a block during prolongation");
    Gpu<Cell> result(size_t(n)*BS);next.cells=result.p;
    prolong<<<n,BS>>>(g,next,ctrl,jets.p,o);
    replace(index,active);replace(keys,newkeys);replace(cells,result);
    g=next;blocks=n;sync_gpu();
    rec.metric("continued_blocks",n);rec.stage("continue_field",t);
}
}
