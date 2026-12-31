// The same perturbation in inverse depth corresponds to different pixel
// displacements in the supporting views. Estimate each local peak at a
// constant *image* spacing. Transform curvature and offset to common
// inverse-depth units before accumulating the normal equation.
namespace parallax {
template<int taps>
__device__ __forceinline__ float peak(const Photo<false,taps>& a,Level l,int view,
                                      float x,float y,float xx,float xy,float yx,float yy){
    float sum=0,norm=0,dot=0;
    #pragma unroll
    for(int j=0;j<taps;++j){
        float u=taps_u[a.tap(j)],v=taps_v[a.tap(j)];
        float p=texel(view,x+xx*u+yx*v,y+xy*u+yy*v)*255.f-a.mean;
        sum+=p;norm+=p*p;dot+=p*a.tex[j];
    }
    float variance=fmaxf(0.f,norm-(1.f/taps)*sum*sum);
    float ncc=dot*rsqrtf((a.energy+6.f*l.contrast)*(variance+6.f*l.contrast));
    float ssd=(2.f*dot)/(a.energy+variance+.001f*sum*sum+12.f*l.contrast);
    return .6f*ncc+.4f*ssd;
}
template<int taps>
__device__ __forceinline__ Plane solve(const Photo<false,taps>& a,Level l,int v,Plane p){
    if(!(p.r>l.rlow&&p.r<l.rhigh))return p;
    auto opt=l.info;
    float lhs=opt.anchor,rhs=0,quality=0,first=0,second=0;
    float unit=l.step/l.cams[v].fx;
    #pragma unroll 1
    for(int j=0;j<l.budget;++j){
        Warp w=l.warps[v*l.ncheck+(a.choices?a.choices[j]:j)];
        V h=w.origin+w.du*a.u+w.dv*a.v+w.baseline*p.r;
        float iz=__frcp_rn(h.z),x=h.x*iz,y=h.y*iz;
        if(h.z<.25f||x<2.f||x>l.iw-2.f||y<2.f||y>l.ih-2.f)continue;
        V rx=w.du+w.baseline*p.dx,ry=w.dv+w.baseline*p.dy;
        float xx=(rx.x-rx.z*x)*iz,xy=(rx.y-rx.z*y)*iz;
        float yx=(ry.x-ry.z*x)*iz,yy=(ry.y-ry.z*y)*iz;
        float det=xx*yy-xy*yx;
        if(det<.18f||det>5.f)continue;
        float gain=l.scale*p.r*unit*iz;
        float dx=(w.baseline.x-w.baseline.z*x)*gain,dy=(w.baseline.y-w.baseline.z*y)*gain;
        float v2=dx*dx+dy*dy;
        // Most of the gain of a wide baseline, with bounded leverage
        // if a single camera has a very sharp but biased match.
        float span=opt.bracket*rsqrtf(v2+.015625f);
        float left=0,center=0,right=0;
        #pragma unroll 1
        for(int k=-1;k<=1;++k){
            float f=peak(a,l,w.src,x*l.scale+k*dx*span,y*l.scale+k*dy*span,
                         xx*l.window,xy*l.window,yx*l.window,yy*l.window);
            if(k<0)left=f;
            else if(k==0)center=f;
            else right=f;
        }
        float c=2.f*center-left-right;
        float slope=.5f*(right-left);
        float limit=fmaxf(.035f,fmaxf(c,fabsf(slope)));
        float d=slope/limit;
        float corr=fmaxf(center,fmaxf(left,right));
        float good=__saturatef((corr-.21f)*(1.f/.79f));
        float agree=__saturatef((center-.15f)*(1.f/.65f));
        float cert=good*good*(.17f+.83f*agree);
        float hess=fminf(.72f,limit)/(span*span+.12f);
        float shift=d*span;
        float wgt=cert*hess/(1.f+opt.robust*shift*shift);
        lhs+=wgt;rhs+=wgt*shift;
        float base=__saturatef((center-.30f)*(1.f/.7f));
        float val=base*base*__saturatef(.4f+6.f*hess);
        quality+=val;
        second=fmaxf(second,fminf(first,val));first=fmaxf(first,val);
    }
    float delta=rhs/fmaxf(.000001f,lhs);
    float r=p.r*(1.f+unit*opt.adjust*fminf(3.f,fmaxf(-3.f,delta)));
    if(r>l.rlow && r<l.rhigh)p.r=r;
    float confidence=.6f*first+.4f*second+.5f*quality;
    p.score+=opt.certainty*(confidence-p.score);
    return p;
}
// Cheap screening by the central photometric cost. Optional modulation by
// coarse evidence protects boundaries with one very strong fine-scale alias.
template<int taps>
__global__ void lift(Level l,const Plane* previous,int pw,int ph,Plane* map,int mode,int first){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z+first;
    if(x>=l.w||y>=l.h)return;
    Photo<false,taps> ref;
    ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    Plane win{1.f/l.median[v],0,0,-1};
    float top=-1;
    #pragma unroll 1
    for(int j=0;j<min(4,mode);++j){
        int d=(j&&mode==2)?1+((x+y+v)&1):j;
        int a=min(pw-1,max(0,x/2+((d&1)?((x&1)?1:-1):0)));
        int b=min(ph-1,max(0,y/2+((d&2)?((y&1)?1:-1):0)));
        Plane p=previous[(v*ph+b)*pw+a].shift((x-2*a-.5f)*l.step,(y-2*b-.5f)*l.step);
        float cost=ref.score(l,p,v);
        if(cost<0)continue;
        float rank=cost+l.info.weight*__saturatef(p.score*.5f);
        if(rank>top){top=rank;p.score=cost;win=p;}
    }
    if(top>=0)win=solve(ref,l,v,win);
    map[l.index(v-first,x,y)]=win;
}
}
