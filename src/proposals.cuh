namespace proposals {
__device__ inline Plane transfer(Level l,Warp w,float u,float v,float seed,int pw,int ph,
                                 const Plane* parents,float tolerance){
    V A=w.origin+w.du*u+w.dv*v;
    V h=A+w.baseline*seed;
    if(!(h.z>.25f))return {};
    float x=h.x/h.z,y=h.y/h.z;
    if(x<0||y<0||x>=l.iw||y>=l.ih)return {};
    int step=2*l.step;
    int a=min(pw-1,int(x/step)),b=min(ph-1,int(y/step));
    Plane p=parents[(w.src*ph+b)*pw+a];
    if(!(p.score>.01f))return {};
    V f=pullback(A,w.du,w.dv,w.baseline,(a+.5f)*step,(b+.5f)*step,p.r,p.dx,p.dy);
    if(!(f.x>l.rlow&&f.x<l.rhigh)||fabsf(f.x-seed)>tolerance*seed)return {};
    return {f.x,f.y,f.z,p.score};
}
// Depth disagreement alone is ambiguous for two different slanted planes.
// Estimate the RMS motion over a patch using the local projection Jacobian
// and update the remaining pool after each choice. Scores of earlier
// hypotheses affect selection, never the final photometric objective.
template<int taps,int N>
__global__ void select(Level l,const Plane* parents,int pw,int ph,Plane* map,int first,PoolOptions opt,float radius){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z+first;
    if(x>=l.w||y>=l.h)return;
    float u=(x+.5f)*l.step,w=(y+.5f)*l.step;
    Photo<false,taps> ref;
    ref.init(l,u,w,v);
    Plane pool[N];
    float merit[N];
    float seed=1.f/l.median[v],top=-1;
    #pragma unroll
    for(int j=0;j<4;++j){
        int a=min(pw-1,max(0,x/2+((j&1)?((x&1)?1:-1):0)));
        int b=min(ph-1,max(0,y/2+((j&2)?((y&1)?1:-1):0)));
        Plane p=parents[(v*ph+b)*pw+a].shift((x-2*a-.5f)*l.step,(y-2*b-.5f)*l.step);
        float quality=(p.r>l.rlow&&p.r<l.rhigh)?fmaxf(.003f,p.score):-1.f;
        if(quality>0&&opt.chroma>0){
            float gray=texel(v,(2*a+1)*l.step*l.scale,(2*b+1)*l.step*l.scale)*255.f;
            float dif=gray-ref.mean;
            quality/=1.f+opt.chroma*dif*dif;
        }
        merit[j]=quality*(j==0?opt.home:1.f);
        if(merit[j]>top){top=merit[j];seed=p.r;}
        pool[j]=p;
    }
    float scale=0;
    #pragma unroll
    for(int j=0;j<(N==4?2:4);++j){
        if(j>=l.budget)break;
        Warp h=l.warps[v*l.ncheck+(ref.choices?ref.choices[j]:j)];
        V a=h.origin+h.du*u+h.dv*w+h.baseline*seed;
        float z=1.f/fmaxf(.5f,a.z);
        float dx=(h.baseline.x-a.x*z*h.baseline.z)*z*l.scale;
        float dy=(h.baseline.y-a.y*z*h.baseline.z)*z*l.scale;
        scale=fmaxf(scale,dx*dx+dy*dy);
        if constexpr(N>4){
            Plane p{};
            if(j<opt.exchange)p=transfer(l,h,u,w,seed,pw,ph,parents,opt.band);
            pool[4+j]=p;
            merit[4+j]=p.r>0?p.score*opt.foreign:-1.f;
        }
    }
    if constexpr(N>4){
        #pragma unroll
        for(int j=0;j<4;++j)if(j>=l.budget){pool[4+j]=Plane{};merit[4+j]=-1;}
    }
    Plane best{1.f/l.median[v],0,0,-1};
    float variance=l.window*l.window*opt.tilt/(l.scale*l.scale);
    float inv=1.f/fmaxf(.00001f,opt.disparity*opt.disparity);
    #pragma unroll 1
    for(int k=0;k<opt.picks;++k){
        int id=-1;top=-.5f;
        Plane c{};
        #pragma unroll
        for(int j=0;j<N;++j)if(merit[j]>top){top=merit[j];id=j;c=pool[j];}
        if(id<0||top<0)break;
        ref.offer(l,v,c,best);
        #pragma unroll
        for(int j=0;j<N;++j){
            Plane p=pool[j];
            float a=p.r-c.r,b=p.dx-c.dx,d=p.dy-c.dy;
            float d2=(a*a+variance*(b*b+d*d))*scale;
            float discount=(d2*inv+.0125f)/(1.f+d2*inv);
            merit[j]=(j==id||d2<opt.trim*opt.trim||merit[j]<0)?-1.f:merit[j]*discount;
        }
    }
    if(radius>0&&best.score>=0)best=parabolic(l,ref,best,v,radius);
    map[l.index(v-first,x,y)]=best;
}
template<int N>
void launch(dim3 grid,dim3 block,Level l,const Plane* prev,int pw,int ph,Plane* map,int first,const Options& o){
    switch(o.fine_patch){
    case 5:select<5,N><<<grid,block>>>(l,prev,pw,ph,map,first,o.shortlist,o.refine);break;
    case 9:select<9,N><<<grid,block>>>(l,prev,pw,ph,map,first,o.shortlist,o.refine);break;
    case 13:select<13,N><<<grid,block>>>(l,prev,pw,ph,map,first,o.shortlist,o.refine);break;
    }
}
}
