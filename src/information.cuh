// An alternative scorer for the last one or two plane lifts. A candidate
// warp at high parallax only improves triangulation if its motion crosses
// measured contrast in the reference. Reuse the reference patch for both
// the support weights and the normalized directional information.
template<int taps> struct Directional {
    using Layout=Photo<false,taps>;
    float values[taps],weights[taps];
    float mean,energy,u,v,radius;
    V tensor;
    const unsigned char* choices;
    static __device__ __forceinline__ float tx(int i){return taps_u[Layout::tap(i)];}
    static __device__ __forceinline__ float ty(int i){return taps_v[Layout::tap(i)];}
    __device__ void init(Level l,float x,float y,int camera){
        auto o=l.info;
        u=x;v=y;
        choices=nullptr;
        if(l.local){
            int tw=(l.iw+l.tile-1)/l.tile,th=(l.ih+l.tile-1)/l.tile;
            int tile=(camera*th+min(int(y)/l.tile,th-1))*tw+min(int(x)/l.tile,tw-1);
            choices=l.local+tile*l.nsrc;
        }
        float w=l.window,rx=x*l.scale,ry=y*l.scale;
        float center=texel(camera,rx,ry)*255.f;
        float gx=(texel(camera,rx+w,ry)-texel(camera,rx-w,ry))*255.f;
        float gy=(texel(camera,rx,ry+w)-texel(camera,rx,ry-w))*255.f;
        tensor=V{gx*gx+36,2.f*gx*gy,gy*gy+36}*(1.f/(gx*gx+gy*gy+72));
        // Expand the patch in flat areas at constant lookup count.
        radius=w*(1.f+o.flat/(1.f+(gx*gx+gy*gy)*.003f));
        float sum=0.f,mass=0.f,ir=1.f/(o.range*o.range);
        #pragma unroll
        for(int i=0;i<taps;++i){
            float q=texel(camera,rx+radius*tx(i),ry+radius*ty(i))*255.f;
            float d=q-center;
            float weight=o.floor+(1.f-o.floor)/(1.f+d*d*ir);
            weights[i]=weight;values[i]=q;
            sum+=q*weight;mass+=weight;
        }
        mean=sum/mass;
        energy=0.f;
        #pragma unroll
        for(int i=0;i<taps;++i){
            weights[i]*=taps/mass;
            float delta=values[i]-mean;
            values[i]=weights[i]*delta;
            energy+=values[i]*delta;
        }
    }
    __device__ __forceinline__ float score(Level l,Plane p,int view)const{
        if(!(p.r>l.rlow&&p.r<l.rhigh))return -1.f;
        auto o=l.info;
        float top=0,second=0,total=0;
        #pragma unroll 1
        for(int j=0;j<l.budget;++j){
            Warp w=l.warps[view*l.ncheck+(choices?choices[j]:j)];
            V h=w.origin+w.du*u+w.dv*v+w.baseline*p.r;
            float iz=__frcp_rn(h.z),x=h.x*iz,y=h.y*iz;
            if(h.z<.25f||x<=2||y<=2||x>=l.iw-2||y>=l.ih-2)continue;
            V a=w.du+w.baseline*p.dx,b=w.dv+w.baseline*p.dy;
            float ax=(a.x-a.z*x)*iz,ay=(a.y-a.z*y)*iz;
            float bx=(b.x-b.z*x)*iz,by=(b.y-b.z*y)*iz;
            float det=ax*by-ay*bx;
            if(det<.18f || det>5.f)continue;
            float sum=0,sq=0,dot=0;
            #pragma unroll
            for(int i=0;i<taps;++i){
                float sx=x*l.scale+radius*(ax*tx(i)+bx*ty(i));
                float sy=y*l.scale+radius*(ay*tx(i)+by*ty(i));
                float g=texel(w.src,sx,sy)*255.f-mean;
                sum+=g*weights[i];sq+=g*g*weights[i];dot+=g*values[i];
            }
            float var=fmaxf(0.f,sq-sum*sum*(1.f/taps));
            float ncc=dot*rsqrtf((energy+6.f*l.contrast)*(var+6.f*l.contrast));
            float rel=(2*dot)/(energy+var+.001f*sum*sum+12.f*l.contrast);
            float cost=fmaxf(.6f*ncc+.4f*rel-.30f,0.f)*(1.f/.70f);
            // Invert the plane warp Jacobian to express source parallax
            // as a movement in the reference texture coordinates.
            float dx=w.baseline.x-x*w.baseline.z;
            float dy=w.baseline.y-y*w.baseline.z;
            float du=by*dx-bx*dy,dv=ax*dy-ay*dx;
            float energy_dir=tensor.dot(V{du*du,du*dv,dv*dv});
            float align=(energy_dir+1.e-6f)/(du*du+dv*dv+2.e-6f);
            float wgt=1.f+o.power*(align*2.f-1.f);
            float val=cost*cost*wgt;
            total+=val;second=fmaxf(second,fminf(top,val));top=fmaxf(top,val);
        }
        return .6f*top+.4f*second+.5f*total;
    }
    __device__ __forceinline__ void offer(Level l,int view,Plane p,Plane& best)const{
        float s=score(l,p,view);
        if(s>best.score){p.score=s;best=p;}
    }
};
