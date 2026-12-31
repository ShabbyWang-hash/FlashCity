// Subpixel triangulation using local brightness-compensated alignment.
// A tilted reference plane has three unknown corrections in disparity units.
// Every eligible peer contributes a linear observation per reference tap.
// The brightness offset is eliminated independently per peer, then the 3x3
// plane system is solved once. No renderer, training loop or learned weights.
namespace alignment {
struct Params {
    int peers,steps;
    float radius,range,tilt,bias,geometry,trust,prior,delta;
};
struct Gram {
    float xx,xy,xz,yy,yz,zz;
    V rhs;
    __device__ void update(V p,float e,float w){
        V q=p*w;
        xx+=q.x*p.x;xy+=q.x*p.y;xz+=q.x*p.z;
        yy+=q.y*p.y;yz+=q.y*p.z;zz+=q.z*p.z;
        rhs=rhs+q*e;
    }
    __device__ void merge(Gram a,float w){
        xx+=a.xx*w;xy+=a.xy*w;xz+=a.xz*w;
        yy+=a.yy*w;yz+=a.yz*w;zz+=a.zz*w;
        rhs=rhs+a.rhs*w;
    }
    __device__ V solve(float prior,float tilt){
        float rx=prior+.045f*xx;
        if(tilt<=0.f)return {rhs.x/(xx+rx),0,0};
        float r=(prior*4.f+xx*.38f)/tilt;
        V a{xx+rx,xy,xz},b{xy,yy+r,yz},c{xz,yz,zz+r};
        V row=b.cross(c);
        float rdet=1.f/fmaxf(1.e-8f,a.dot(row));
        return V{rhs.dot(row),rhs.dot(c.cross(a)),rhs.dot(a.cross(b))}*rdet;
    }
};
__device__ inline float clamp_step(float x,float s){
    return fminf(s,fmaxf(-s,x));
}
__global__ void align_planes(Level l,Level coarse,const Plane* parents,Plane* map,int first,Params a){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,cam=blockIdx.z+first;
    if(x>=l.w||y>=l.h)return;
    int id=l.index(cam-first,x,y);
    Plane p=map[id];
    if(!(p.r>l.rlow && p.r<l.rhigh && p.score>.04f))return;
    float u=(x+.5f)*l.step,v=(y+.5f)*l.step;
    float ref[TAPS],w0[TAPS];
    float mid=texel(cam,u*l.scale,v*l.scale)*255.f;
    float step=a.radius/l.scale;
    // Smooth bilateral window with a minimum spatial tail.
    #pragma unroll
    for(int k=0;k<TAPS;k++){
        float i=taps_u[k],j=taps_v[k];
        float z=texel(cam,u*l.scale+i*a.radius,v*l.scale+j*a.radius)*255.f;
        float e=(z-mid)/a.range;
        ref[k]=z;
        w0[k]=(.12f+.88f/(1.f+e*e))/(1.f+.10f*(i*i+j*j));
    }
    const unsigned char* local=l.local;
    if(local){
        int tw=(l.iw+l.tile-1)/l.tile,th=(l.ih+l.tile-1)/l.tile;
        int tile=(cam*th+min(int(v)/l.tile,th-1))*tw+min(int(u)/l.tile,tw-1);
        local+=tile*l.nsrc;
    }
    float fx=l.cams[cam].fx;
    float good=0.f;
    #pragma unroll 1
    for(int pass=0;pass<a.steps;++pass){
        Gram total{};
        good=0.f;
        float dr=p.r/fx;
        #pragma unroll 1
        for(int j=0;j<a.peers;++j){
            Warp w=l.warps[cam*l.ncheck+(local?local[j]:j)];
            V h=w.origin+w.du*u+w.dv*v+w.baseline*p.r;
            float iz=__frcp_rn(h.z),sx=h.x*iz,sy=h.y*iz;
            if(h.z<.32f||sx<3||sy<3||sx>l.iw-3||sy>l.ih-3)continue;
            V A=w.du+w.baseline*p.dx,B=w.dv+w.baseline*p.dy;
            float ax=(A.x-sx*A.z)*iz,ay=(A.y-sy*A.z)*iz;
            float bx=(B.x-sx*B.z)*iz,by=(B.y-sy*B.z)*iz;
            float det=ax*by-ay*bx;
            if(!(det>.22f&&det<4.f))continue;
            float geometry=1.f;
            if(a.geometry>0){
                int i=int(sx/coarse.step),t=int(sy/coarse.step);
                Plane peer=parents[coarse.index(w.src,i,t)];
                float q=peer.at(sx-(i+.5f)*coarse.step,sy-(t+.5f)*coarse.step);
                float error=(q*h.z/p.r-1.f)/a.geometry;
                if(error>4.f && peer.score>.45f)continue; // occluded
                geometry=.15f+.85f*fminf(1.f,peer.score*1.2f)/(1.f+error*error);
            }
            float vx=(w.baseline.x-w.baseline.z*sx)*(iz*dr*l.scale);
            float vy=(w.baseline.y-w.baseline.z*sy)*(iz*dr*l.scale);
            float speed=sqrtf(vx*vx+vy*vy);
            if(speed<.015f)continue;
            float dx=vx*(a.delta/speed),dy=vy*(a.delta/speed);
            float ds=.5f*speed/a.delta;
            Gram g{};
            V mean{};
            float sum=0,mse=0,weight=0,texture=0;
            #pragma unroll 1
            for(int k=0;k<TAPS;++k){
                float i=taps_u[k],t=taps_v[k];
                float X=sx*l.scale+(ax*i+bx*t)*a.radius;
                float Y=sy*l.scale+(ay*i+by*t)*a.radius;
                float f=texel(w.src,X,Y)*255.f;
                float g1=texel(w.src,X+dx,Y+dy)*255.f;
                float g0=texel(w.src,X-dx,Y-dy)*255.f;
                float b=ref[k]-f,grad=(g1-g0)*ds;
                float norm=1.f/(1.f+b*b/(100.f+.23f*(g1-g0)*(g1-g0)));
                float wt=w0[k]*norm;
                V row{grad,grad*i,grad*t};
                g.update(row,b,wt);
                mean=mean+row*wt;
                sum+=wt*b;mse+=wt*b*b;weight+=wt;
                texture+=wt*(g1-g0)*(g1-g0);
            }
            if(weight<.35f)continue;
            float inv=1.f/weight;
            g.update(mean,sum,-a.bias*inv);
            float e2=fmaxf(.0f,(mse-a.bias*sum*sum*inv)*inv);
            // Cauchy weight on the patch residual. Limit how much a single
            // steep edge or a saturated observation can dominate the solve.
            float confidence=geometry*weight/(weight+1.7f)/(1.f+e2/(15.f+.13f*texture*inv));
            float gain=confidence*rsqrtf(1.f+.0025f*g.xx);
            total.merge(g,gain);
            good+=confidence*(texture/(texture+12.f));
        }
        V s=total.solve(a.prior,a.tilt);
        p.r+=dr*clamp_step(s.x,1.6f);
        p.dx+=(dr/step)*clamp_step(s.y,.38f);
        p.dy+=(dr/step)*clamp_step(s.z,.38f);
    }
    if(p.r>l.rlow && p.r<l.rhigh){
        p.score*=1.f+a.trust*(fminf(1.25f,good*.85f)-1.f);
        map[id]=p;
    }
}
}
