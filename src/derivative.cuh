// Recover a local tangent from the *verified* inverse depths. Recompute
// after virtual-camera corrections so that the slope and depth agree.
// Relative inverse depth is affine in normalized image coordinates for
// a world plane, including with a non-central principal point.
namespace derivative {
struct Chart {
    float aa=0,ab=0,bb=0,ac=0,bc=0;
    __device__ void observe(float x,float y,float z,float w){
        aa+=w*x*x;ab+=w*x*y;bb+=w*y*y;ac+=w*x*z;bc+=w*y*z;
    }
    __device__ float2 solve()const{
        float a=aa+.125f,d=bb+.125f;
        float inv=1.f/(a*d-ab*ab);
        return {(d*ac-ab*bc)*inv,(a*bc-ab*ac)*inv};
    }
};
__device__ signed char compact(float x){
    return static_cast<signed char>(__float2int_rn(copysignf(fminf(127.f,sqrtf(2048.f*fabsf(x))),x)));
}
__global__ void estimate(Channel<false> z,Channel<true> weight,const Camera* cams,int w,int h,
                         float step,int radius,float cutoff,char2* out){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=w||y>=h)return;
    int i=(v*h+y)*w+x;
    float center=z[i];
    if(!(center>0.f)){out[i]={0,0};return;}
    float fx=cams[v].fx,fy=cams[v].fy;
    float f=fx/step;
    float2 grad{};
    #pragma unroll
    for(int pass=0;pass<2;++pass){
        Chart q;
        float tau=pass?cutoff:3.5f;
        #pragma unroll 1
        for(int k=0;k<16;++k){
            int r=k<8?radius:(radius+1)/2;
            if(radius==1 && k>=8)break;
            int j=(k&7)+((k&7)>=4);
            int dx=j%3-1,dy=j/3-1;
            int a=x+dx*r,b=y+dy*r;
            if(unsigned(a)>=w||unsigned(b)>=h)continue;
            int id=(v*h+b)*w+a;
            float sample=z[id];
            if(!(sample>0.f))continue;
            float height=(center/sample-1.f)*(f/r);
            float e=(height-dx*grad.x-dy*grad.y)/tau;
            float quality=weight?fminf(1.f,.67f*weight[id]):1.f;
            float mass=quality/(1.f+e*e);
            if(fabsf(e)<4.f)q.observe(dx,dy,height,mass*(k<8?1.f:.6f));
        }
        grad=q.solve();
    }
    out[i]={compact(grad.x),compact(grad.y*fy/fx)};
}
}
void derive_planes(const Scene& s,Data& data,Depth& d,const Options& o,Record& rec){
    Timer t;
    d.compact_slope.resize(d.z.n);
    dim3 grid(ceildiv(d.w,32),ceildiv(d.h,8),s.n());
    derivative::estimate<<<grid,dim3(32,8)>>>(d.values(),d.weights(),data.cams.p,d.w,d.h,
        float(d.step),o.derive_planes,o.slope_cutoff,d.compact_slope.p);
    rec.stage("derive_planes",t);
}
