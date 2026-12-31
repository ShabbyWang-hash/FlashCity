// A plane in the source image induces an exact *linear* residual on the
// reference ray. For source homogeneous coordinates H(r)=A+rB and source
// inverse depth Q, H_z(r)*Q(H_xy(r)/H_z(r))-r is affine in reference
// inverse depth r. This lets us intersect sloped surfaces without a 3D solve.
struct RayFit{
    int mode,votes;
    float tol,photo,pixels,gain,opposition,power;
    int pairing=0,budget=0;
    const unsigned char* plan=nullptr;
};
template<int footprint,bool quad=false,bool designed=false,class Source>
__device__ __forceinline__ float2 intersect_plane(Level l,Source input,RayFit opts,Plane p,float u,float t,int v){
    if(!(p.score>=opts.photo && p.r>l.rlow && p.r<l.rhigh))return {};
    int count=0;
    float total=0,adjust=0,against=0;
    int views=quad&&opts.budget?opts.budget:l.ncheck;
    const unsigned char* schedule=nullptr;
    if constexpr(designed){
        int tile=view_design::tile_id(v,l.iw,l.ih,l.tile,int(u),int(t));
        schedule=opts.plan+tile*(views+1);
        views=schedule[0];
    }
    #pragma unroll 1
    for(int slot=0;slot<views;++slot){
        int j=slot;
        if constexpr(designed)j=schedule[slot+1];
        Warp w=l.warps[v*l.ncheck+j];
        V h=w.origin+w.du*u+w.dv*t+w.baseline*p.r;
        float iz=__frcp_rn(h.z),a=h.x*iz,b=h.y*iz;
        if(h.z<.3f || a<0 || a>=l.iw || b<0 || b>=l.ih)continue;
        float s=a/l.step-.5f,r=b/l.step-.5f;
        int px=__float2int_rd(s),py=__float2int_rd(r);
        // Load the complete source footprint before computing the
        // parallax gate. Clamp address arithmetic at image borders.
        // Invalid taps are discarded in the same order as the scalar path.
        unsigned word[4];
        if constexpr(quad&&footprint==4){
            int x0=max(0,px),x1=min(l.w-1,px+1),y0=max(0,py),y1=min(l.h-1,py+1);
            const unsigned* row=input.words+w.src*l.h*l.w;
            word[0]=row[y0*l.w+x0];word[1]=row[y0*l.w+x1];
            word[2]=row[y1*l.w+x0];word[3]=row[y1*l.w+x1];
        }
        float dx=(w.baseline.x-w.baseline.z*a)*p.r*iz;
        float dy=(w.baseline.y-w.baseline.z*b)*p.r*iz;
        pair_vote::Pair pair{};
        if constexpr(footprint==2){
            static_assert(quad);
            float phase=pair_vote::fraction(v,w.src,j);
            pair=pair_vote::choose(px,py,s-px,r-py,dx,dy,opts.pairing,phase);
            const unsigned* row=input.words+w.src*l.h*l.w;
            #pragma unroll
            for(int k=0;k<2;++k){
                int x=min(l.w-1,max(0,pair.column(k))),y=min(l.h-1,max(0,pair.row(k)));
                word[k]=row[y*l.w+x];
            }
        }
        float sensitivity=sqrtf(dx*dx+dy*dy);
        float threshold=opts.tol;
        if(opts.pixels>0.f)threshold=fminf(threshold,opts.pixels/fmaxf(sensitivity,1.f));
        float best=0,correction=0,free=0;
        constexpr int taps=quad?footprint:1;
        #pragma unroll taps
        for(int k=0;k<footprint;++k){
            int sx=footprint==1?int(a/l.step):px+(k&1);
            int sy=footprint==1?int(b/l.step):py+(k>>1);
            if constexpr(footprint==2){sx=pair.column(k);sy=pair.row(k);}
            if(unsigned(sx)>=l.w || unsigned(sy)>=l.h)continue;
            Plane q;
            if constexpr(quad)q=input.decode(word[k]);
            else q=input[l.index(w.src,sx,sy)];
            if(q.score<.5f*opts.photo)continue;
            float du=a-(sx+.5f)*l.step,dv=b-(sy+.5f)*l.step;
            float qs=q.at(du,dv);
            float residual=(qs*h.z-p.r)/p.r;
            float slope=qs*w.baseline.z+q.dx*(w.baseline.x-a*w.baseline.z)+
                        q.dy*(w.baseline.y-b*w.baseline.z);
            float denom=1.f-slope;
            if(!(denom>.17f && denom<5.f))continue;
            float err=residual/denom;
            float center=footprint==1?1.f:fmaxf(0.f,(1.f-fabsf(s-sx))*(1.f-fabsf(r-sy)));
            if constexpr(footprint==2)center=pair.weight(k);
            if(err< -2.f*threshold)free+=center*fminf(1.f,q.score);
            if(fabsf(err)>=threshold)continue;
            float weight=1.f/(1.f+9.f*err*err/(threshold*threshold));
            weight*=fminf(1.f,.5f+q.score);
            if(quad || opts.mode==3){
                weight*=center;
                correction+=err*weight;best+=weight;
            }else{
                weight*=.3f+.7f*center;
                if(weight>best){best=weight;correction=err*weight;}
            }
        }
        if(best>.025f){
            ++count;
            float parallax=opts.power>0.f?__powf(fminf(1.5f,sensitivity/180.f),opts.power):1.f;
            total+=parallax*best;
            adjust+=parallax*correction;
        }else against+=free;
    }
    if(count>=opts.votes){
        float value=p.r*(1.f+opts.gain*adjust/(2.f+total));
        if(!(value>l.rlow && value<l.rhigh))return {};
        float supporting=(.35f+fminf(2.5f,total))*(.5f+fminf(1.5f,p.score));
        return {1.f/value,supporting*(1.f+total)/(1.f+total+opts.opposition*against)};
    }
    return {};
}
template<int footprint>
__global__ void triangulate_rays(Level l,const Plane* input,float* depth,float* confidence,RayFit opts){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    float2 h=intersect_plane<footprint>(l,input,opts,input[i],(x+.5f)*l.step,(y+.5f)*l.step,v);
    depth[i]=h.x;confidence[i]=h.y;
}
