// Complete weakly textured regions only when independent image lines
// bracket a common surface and the other photographs support that surface.
// Proposals are computed before any are applied, including across cameras.
namespace {
struct Brackets {
    Channel<false> depth;
    Channel<true> weight;
    const Camera* cams;
    const unsigned char* image;
    const int* sources;
    int w,h,iw,ih,cw,ch,color_step,step,ncheck,stride,nx,ny;
    V up;
    int mode,span,rays;
    float near,far,color,min_mass,band,gain,views;
    __device__ int index(int x,int y,int v)const{return (v*h+y)*w+x;}
    __device__ V rgb(float x,float y,int v)const{
        const unsigned char* q=image+3ull*((v*ch+min(int(y)/color_step,ch-1))*cw+min(int(x)/color_step,cw-1));
        return {float(q[0]),float(q[1]),float(q[2])};
    }
};
struct Support {float z,drop,span;};
__device__ Support endpoint(Brackets m,int u,int t,int v,int dx,int dy,V pixel) {
    Camera c=m.cams[v];
    int span=m.span/m.step;
    for(int r=1;r<=span;r+=max(1,r/9)){
        int x=u+dx*r,y=t+dy*r;
        if(unsigned(x)>=m.w || unsigned(y)>=m.h)break;
        int offset=m.index(x,y,v);
        float z=m.depth[offset];
        if(!(z>=m.near && z<=m.far && m.weight[offset]>=m.min_mass))continue;
        float a=(x+.5f)*m.step,b=(y+.5f)*m.step;
        float d=(pixel-m.rgb(a,b,v)).norm2()/(m.color*m.color);
        if(d>27.f && r>4)break;
        int n=0;
        float sum=0;
        for(int k=0;k<4;++k){
            int i=x+(k==0)-(k==1),j=y+(k==2)-(k==3);
            if(unsigned(i)>=m.w || unsigned(j)>=m.h)continue;
            int q=m.index(i,j,v);
            float other=m.depth[q];
            if(other>0 && fabsf(z-other)<m.band && m.weight[q]>.5f*m.min_mass){sum+=other;++n;}
        }
        if(n>=2){
            z=(z+sum)/(1+n);
            return {z,-c.ray(a,b).dot(m.up)*z,float(r)};
        }
    }
    return {};
}
__device__ float confirm(Brackets m,int v,V color,V point,float scale){
    float agree=0,free=0;
    #pragma unroll 1
    for(int j=0;j<m.ncheck;++j){
        int k=m.sources[v*m.ncheck+j];
        Camera other=m.cams[k];
        V q=other.project(point);
        if(q.z<m.near || q.z>m.far || q.x<0 || q.x>=m.iw || q.y<0 || q.y>=m.ih)continue;
        int index=m.index(int(q.x/m.step),int(q.y/m.step),k);
        float z=m.depth[index];
        if(z>m.near && z<q.z-2*m.band)continue;
        float d=(m.rgb(q.x,q.y,k)-color).norm2()/(m.color*m.color);
        if(z>q.z+2*m.band && m.weight[index]>.5f*m.min_mass)free+=1.f;
        else if(d<9.f){
            float parallax=fminf(1.f,(other.center-m.cams[v].center).norm()/(scale*.08f));
            agree+=parallax*(1.f+float(z>0 && fabsf(z-q.z)<m.band))/(1.f+d/3.f);
        }
    }
    return agree/(1.f+free);
}
__global__ void propose(Brackets m,float4* candidates){
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(i>=m.nx || j>=m.ny)return;
    int dest=(v*m.ny+j)*m.nx+i;
    candidates[dest]={};
    int x=min(i*m.stride+m.stride/2,m.w-1),y=min(j*m.stride+m.stride/2,m.h-1);
    int id=m.index(x,y,v);
    if(m.depth[id]>0 && m.weight[id]>.5f*m.min_mass)return;
    Camera c=m.cams[v];
    float u=(x+.5f)*m.step,t=(y+.5f)*m.step;
    V ray=c.ray(u,t),pixel=m.rgb(u,t,v);
    float cosine=-ray.dot(m.up);
    float estimates[8],weights[8];
    bool flat[8];
    #pragma unroll 1
    for(int k=0;k<8;++k){
        int dx=delta_x[k],dy=delta_y[k];
        weights[k]=0;estimates[k]=0;flat[k]=false;
        Support a=endpoint(m,x,y,v,dx,dy,pixel);
        if(!a.z)continue;
        Support b=endpoint(m,x,y,v,-dx,-dy,pixel);
        if(!b.z)continue;
        float span=a.span+b.span;
        float width=span*sqrtf(float(dx*dx+dy*dy))*m.step/c.fx;
        float drop=(a.drop*b.span+b.drop*a.span)/span;
        float z=span/(b.span/a.z+a.span/b.z);
        float slope=fmaxf(0.f,fabsf(a.z-b.z)-m.band)/(z*width);
        float delta=fabsf(a.drop-b.drop)/(m.band+.015f*z*width);
        if(m.mode!=2 && cosine>.32f && delta<1.2f){
            estimates[k]=drop/cosine;
            flat[k]=true;
            weights[k]=1.f/(1.f+delta*delta);
        }else if(m.mode!=1 && slope<2.5f && width<.28f){
            estimates[k]=z;
            weights[k]=1.f/(1.f+.3f*slope*slope);
        }
    }
    float best=0,z=0,nflat=0;
    #pragma unroll 1
    for(int k=0;k<8;++k){
        if(weights[k]<=0)continue;
        int n=0;
        float score=0,sum=0,level=0;
        #pragma unroll
        for(int p=0;p<8;++p){
            float err=(estimates[p]-estimates[k])/m.band;
            if(weights[p]>0 && fabsf(err)<1.f){
                float mass=weights[p]/(1.f+4.f*err*err);
                ++n;sum+=estimates[p]*mass;score+=mass;
                if(flat[p])level+=mass;
            }
        }
        if(n>=m.rays && score>best){best=score;z=sum/score;nflat=level/score;}
    }
    if(!(z>m.near && z<m.far))return;
    float count=confirm(m,v,pixel,c.center+ray*z,z);
    if(count<m.views)return;
    float weight=m.gain*fminf(2.f,best*.45f)*fminf(1.5f,count/m.views);
    if(nflat>.5f){
        float dx=-c.rx.dot(m.up)*m.step/(c.fx*cosine*z);
        float dy=-c.ry.dot(m.up)*m.step/(c.fy*cosine*z);
        candidates[dest]={1.f/z,dx,dy,weight};
    }else candidates[dest]={1.f/z,0.f,0.f,weight};
}
__global__ void apply_proposals(Brackets m,const float4* values,float* depth,float* conf){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=m.w||y>=m.h)return;
    int id=m.index(x,y,v);
    if(m.depth[id]>0)return;
    int i=x/m.stride,j=y/m.stride;
    float4 p=values[(v*m.ny+j)*m.nx+i];
    if(p.w<=0.f)return;
    int dx=x-min(m.w-1,i*m.stride+m.stride/2);
    int dy=y-min(m.h-1,j*m.stride+m.stride/2);
    float z=1.f/(p.x+p.y*dx+p.z*dy);
    if(!(z>m.near && z<m.far))return;
    if(conf){depth[id]=z;conf[id]=p.w;}
    else depth[id]=__uint_as_float(((__float_as_uint(z)+128u)&~255u)|unsigned(min(255,max(1,__float2int_rn(40.f*p.w)))));
}
}
void bridge(const Scene& s,Data& data,Depth& d,const Options& o,Record& rec){
    Timer t;
    int stride=std::max(1,o.bridge_step/d.step),nx=ceildiv(d.w,stride),ny=ceildiv(d.h,stride);
    Brackets m{d.values(),d.weights(),data.cams.p,data.rgb.p,data.sources.p,d.w,d.h,s.w,s.h,
        data.cw(),data.ch(),data.rgb_step,d.step,o.ncheck,stride,nx,ny,s.up,
        o.bridge,o.bridge_span,o.bridge_rays,o.zmin,o.zmax,o.bridge_color,o.bridge_min,
        o.pitch*o.bridge_band,o.bridge_weight,o.bridge_views};
    Gpu<float4> candidates(size_t(nx)*ny*s.n());
    dim3 threads(16,8);
    propose<<<dim3(ceildiv(nx,16),ceildiv(ny,8),s.n()),threads>>>(m,candidates.p);
    apply_proposals<<<dim3(ceildiv(d.w,16),ceildiv(d.h,8),s.n()),threads>>>(m,candidates.p,d.z.p,d.conf.p);
    rec.stage("bridge",t);
}
