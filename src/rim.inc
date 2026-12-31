// Optional bounded completion for calibrated RGBA photos of an object.
// Only post-match fusion reads the embedded alpha channel. There is no
// benchmark mask, depth, image index prior, or scene-specific coordinate.
// The visual envelope is an upper bound. It may replace absent stereo
// in a saturated region only after testing the front-facing stereo rays.
namespace rim {
struct Images {
    int w,h,iw,ih;
    const unsigned char* alpha;
    const short* distances;
    __device__ int index(int v,int x,int y)const{return (v*h+y)*w+x;}
    __device__ int pixel(int v,int x,int y)const{
        int a=2*x,b=2*y,j=(v*ih+b)*iw+a;
        return alpha[j]+alpha[j+1]+alpha[j+iw]+alpha[j+iw+1]>=510;
    }
    __device__ float sample(int v,float u,float t)const{
        float x=fminf(w-1.001f,fmaxf(0.f,(u-1.f)*.5f));
        float y=fminf(h-1.001f,fmaxf(0.f,(t-1.f)*.5f));
        int i=int(x),j=int(y),k=index(v,i,j);
        float dx=x-i,dy=y-j;
        float a=distances[k]*(1.f-dx)+distances[k+1]*dx;
        float b=distances[k+w]*(1.f-dx)+distances[k+w+1]*dx;
        return (a*(1.f-dy)+b*dy)*(1.f/32.f);
    }
};
__global__ void seeds(Images a,short2* out){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=a.w||y>=a.h)return;
    int p=a.pixel(v,x,y);
    int u=x*2+1,t=y*2+1;
    short2 q=make_short2(-1,-1);
    if(x>0&&a.pixel(v,x-1,y)!=p)q=make_short2(u-1,t);
    else if(x+1<a.w&&a.pixel(v,x+1,y)!=p)q=make_short2(u+1,t);
    else if(y>0&&a.pixel(v,x,y-1)!=p)q=make_short2(u,t-1);
    else if(y+1<a.h&&a.pixel(v,x,y+1)!=p)q=make_short2(u,t+1);
    out[a.index(v,x,y)]=q;
}
// Truncated jump flooding. The distance is used in a thin band around
// the apparent contour. Full-frame distances are unnecessary.
__global__ void jump(Images a,int step,const short2* src,short2* dst,short* field){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=a.w||y>=a.h)return;
    int best=128*128;
    short2 q=make_short2(-1,-1);
    #pragma unroll
    for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i){
        int u=x+step*i,t=y+step*j;
        if(unsigned(u)>=a.w||unsigned(t)>=a.h)continue;
        short2 p=src[a.index(v,u,t)];
        if(p.x<0)continue;
        int dx=2*x+1-p.x,dy=2*y+1-p.y,d=dx*dx+dy*dy;
        if(d<best){best=d;q=p;}
    }
    int k=a.index(v,x,y);
    if(field)field[k]=rnd(sqrtf(float(best))*(a.pixel(v,x,y)?-32.f:32.f));
    else dst[k]=q;
}
__device__ inline bool inside(V q,Maps m){
    return q.z>=m.zmin&&q.z<=m.zmax&&q.x>=0&&q.y>=0&&q.x<m.iw&&q.y<m.ih;
}
__device__ inline V color(Maps m,V q,int v){
    int x=min(m.cw-1,int(q.x)/m.color_step),y=min(m.ch-1,int(q.y)/m.color_step);
    const unsigned char* p=m.rgb+3ull*((v*m.ch+y)*m.cw+x);
    return V{float(p[0]),float(p[1]),float(p[2])};
}
__device__ inline float whiteness(V c){
    return sat((c.dot(V{.299f,.587f,.114f})-212.f)*(1.f/30.f));
}
__global__ void activate(Grid g,Images im,Maps m,int* active,MomentOptions o){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.nx*g.ny*g.nz)return;
    int3 a=g.coord(k);
    if(a.x<1||a.y<1||a.z<1||a.x>=g.nx-1||a.y>=g.ny-1||a.z>=g.nz-1)return;
    V center=g.pos(a,0)+V{3.5f,3.5f,3.5f}*g.dx;
    float nearest=-1.e5f,light=0;
    int n=0,out=0;
    for(int v=0;v<m.n;++v){
        Camera c=m.cams[v];V q=c.project(center);
        if(!inside(q,m))continue;
        float d=im.sample(v,q.x,q.y)*q.z/(g.dx*c.fx);
        if(d>15.f&&++out>=3)return;
        nearest=fmaxf(nearest,d);
        light+=whiteness(color(m,q,v));++n;
    }
    if(n<.28f*m.n||nearest< -14.f||light<.12f*o.bright*n)return;
    active[k]=1;
}
// Robust upper envelope of signed contour distances. Ignore isolated
// outliers beyond the influence band of the third observation.
__global__ void sample(Grid g,Maps m,Images im,float* phi,MomentOptions o){
    int i=blockIdx.x*BS+threadIdx.x;
    V p=g.pos(g.coord(g.keys[blockIdx.x]),threadIdx.x);
    float a=-60,b=-60,c=-60;
    int count=0;
    for(int v=0;v<m.n;++v){
        Camera cam=m.cams[v];V q=cam.project(p);
        if(!inside(q,m))continue;
        float d=im.sample(v,q.x,q.y)*q.z/(g.dx*cam.fx);
        c=fmaxf(c,fminf(b,d));b=fmaxf(b,fminf(a,d));a=fmaxf(a,d);
        count++;
        if(c>9.f)break;
    }
    float v0=fminf(a,c+o.outlier);
    float field=.79f*v0+.16f*fminf(v0,b)+.05f*c+o.offset;
    phi[i]=count<.28f*m.n?12.f:fminf(12.f,fmaxf(-12.f,field));
}
__device__ float fetch(Grid g,const float* data,int i,int x,int y,int z,float fallback){
    int j=neighbour(g,g.keys[i/BS],i/BS,(i&7)+x,((i>>3)&7)+y,((i>>6)&7)+z);
    return j<0?fallback:data[j];
}
__global__ void diffuse(Grid g,const float* in,float* out,int pass){
    int i=blockIdx.x*BS+threadIdx.x;
    int x=pass==0,y=pass==1,z=pass==2;
    float q=in[i];
    float a=fetch(g,in,i,-x,-y,-z,q)+fetch(g,in,i,x,y,z,q);
    float b=fetch(g,in,i,-2*x,-2*y,-2*z,q)+fetch(g,in,i,2*x,2*y,2*z,q);
    out[i]=(.375f*q+.25f*a+.0625f*b);
}
__global__ void blend(Grid orig,Grid control,Grid next,const float* phi,Maps m,MomentOptions o){
    int k=next.keys[blockIdx.x],j=threadIdx.x,id=blockIdx.x*BS+j;
    int old=orig.index[k],q=control.index[k];
    Cell input=old<0?Cell{missing,make_uchar4(0,0,0,0)}:orig.cells[old*BS+j];
    next.cells[id]=input;
    if(q<0||(input.tsdf!=missing&&o.stitch<=0))return;
    int i=q*BS+j;
    float val=phi[i];
    if(fabsf(val)>3.4f)return;
    V normal{
        fetch(control,phi,i,1,0,0,val)-fetch(control,phi,i,-1,0,0,val),
        fetch(control,phi,i,0,1,0,val)-fetch(control,phi,i,0,-1,0,val),
        fetch(control,phi,i,0,0,1,val)-fetch(control,phi,i,0,0,-1,val)};
    if(normal.norm2()<.05f)return;
    V n=normal.unit(),p=next.pos(next.coord(k),j)-n*(val*next.dx);
    float free=0,uncovered=0,light=0,colors=0;
    int samples=0;
    V rgb{};
    for(int v=0;v<m.n;++v){
        Camera c=m.cams[v];V x=c.project(p);
        if(!inside(x,m))continue;
        V tone=color(m,x,v);
        light+=whiteness(tone);samples++;
        V dir=c.center-p;
        float facing=n.dot(dir)*rsqrtf(dir.norm2());
        if(facing<.1f)continue;
        int at=(v*m.h+int(x.y/m.step))*m.w+int(x.x/m.step);
        float z=m.z[at];
        if(z>m.zmin&&z<m.zmax&&m.conf[at]>.32f){
            float gap=(z-x.z)*facing/(next.dx*o.gate);
            if(gap< -1.f)continue;
            free+=facing*sat(gap-1.f);
        }
        uncovered+=facing;
        float w=facing*facing;
        colors+=w;rgb=rgb+tone*w;
    }
    if(samples<.28f*m.n || light<samples*o.bright || uncovered<o.sight)return;
    if(free>(1.f+uncovered-free)*o.veto || colors<.001f)return;
    float output=val*next.dx;
    if(input.tsdf!=missing){
        float diff=(input.tsdf-output)/next.dx;
        float frac=o.stitch/(1.f+sq(diff)+.03f*input.rgb.w);
        output=input.tsdf+(output-input.tsdf)*frac;
    }else{
        input.rgb=pack(rgb*(1.f/colors));input.rgb.w=0;
    }
    input.tsdf=output;
    next.cells[id]=input;
}
void apply(Grid& g,Maps m,int& blocks,Gpu<int>& index,Gpu<int>& keys,Gpu<Cell>& cells,
           Data& data,MomentOptions o,Record& rec,Timer& t){
    require(m.iw<=16384&&m.ih<=16384&&data.alpha.n==size_t(m.iw)*m.ih*m.n,
            "Foreground envelope requires aligned alpha");
    int w=m.iw/2,h=m.ih/2;
    Gpu<short> distance(size_t(w)*h*m.n);
    Images im{w,h,m.iw,m.ih,data.alpha.p,distance.p};
    {
        Gpu<short2> a(distance.n),b(distance.n);
        dim3 threads(32,8),grid(ceildiv(w,32),ceildiv(h,8),m.n);
        seeds<<<grid,threads>>>(im,a.p);
        for(int step=32;step>=1;step/=2){
            jump<<<grid,threads>>>(im,step,a.p,b.p,nullptr);
            std::swap(a.p,b.p);
        }
        jump<<<grid,threads>>>(im,1,a.p,nullptr,distance.p);
    }
    rec.stage("apparent_contours",t);
    Grid ctrl=g;
    Gpu<int> lookup(g.count()+1),nodes;lookup.zero();ctrl.index=lookup.p;
    activate<<<ceildiv(g.count(),128),128>>>(g,im,m,lookup.p,o);
    int count=0;
    // Use a sum to handle an empty envelope.
    {
        Gpu<int> ids(g.count()+1);
        exclusive(lookup.p,ids.p,g.count()+1);
        count=ids.at(g.count());
        if(!count){rec.metric("envelope_blocks",0);return;}
        require(count<INT_MAX/BS,"Envelope too large");
        nodes.resize(count);ctrl.keys=nodes.p;
        assign_blocks<<<ceildiv(g.count(),256),256>>>(ctrl,ids.p,g.count());
    }
    rec.metric("envelope_blocks",count);
    Gpu<float> phi(size_t(count)*BS),temp(phi.n);
    sample<<<count,BS>>>(ctrl,m,im,phi.p,o);
    for(int pass=0;pass<o.rim;++pass)for(int axis=0;axis<3;++axis){
        diffuse<<<count,BS>>>(ctrl,phi.p,temp.p,axis);
        std::swap(phi.p,temp.p);
    }
    temp.clear();distance.clear();rec.stage("envelope_field",t);
    Grid next=g;
    Gpu<int> active(g.count()+1),newkeys;active.zero();next.index=active.p;
    caps::reserve<<<blocks,32>>>(g,active.p);
    caps::reserve<<<count,32>>>(ctrl,active.p);
    int n=compact_blocks(next,active,newkeys);
    Gpu<Cell> result(size_t(n)*BS);next.cells=result.p;
    blend<<<n,BS>>>(g,ctrl,next,phi.p,m,o);
    caps::replace(index,active);caps::replace(keys,newkeys);caps::replace(cells,result);
    g=next;blocks=n;sync_gpu();
    rec.metric("continued_blocks_rgba",n);rec.stage("verify_envelope",t);
}
}
