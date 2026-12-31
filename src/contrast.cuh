// Warp-resistant local contrast. Use a bounded residual on the already
// filtered scale image. Strong steps do not set the gain of nearby weak
// texture. This changes the stereo comparison only, never model colors.
namespace texture_detail {
struct Settings {
    float shadow,detail,noise,range,blur;
};
__device__ __forceinline__ float tone(float v,float amount){
    // Regularize the square-root derivative just above the black level.
    float s=sqrtf(9.f+v);
    return v+amount*((s-3.f)*(sqrtf(264.f)+3.f)-v);
}
struct Local {
    float sum=0,square=0,weight=0;
    __device__ __forceinline__ void add(float d,float w,float scale){
        float x=d*d*scale;
        w=w/(1.f+x*(1.f+x));
        weight+=w;sum+=w*d;square+=w*d*d;
    }
};
__global__ void transform(const unsigned char* image,unsigned char* output,int w,int h,Settings a){
    int x=int(blockIdx.x*32+threadIdx.x),y=int(blockIdx.y*8+threadIdx.y);
    if(x>=w||y>=h)return;
    int base=blockIdx.z*h*w;
    auto at=[&](int dx,int dy)->float{
        return image[base+min(h-1,max(0,y+dy))*w+min(w-1,max(0,x+dx))];
    };
    float v=at(0,0);
    float central=.25f*(at(1,0)+at(-1,0)+at(0,1)+at(0,-1));
    float b=v+a.blur*(central-v);
    float q=tone(b,a.shadow);
    if(a.detail>0){
        Local t;t.add(0,2.f,a.range);
        #pragma unroll
        for(int m=0;m<4;++m){
            int u=(m==0)-(m==2),j=(m==1)-(m==3);
            t.add(at(u,j)-v,1.35f,a.range);
            t.add(at(2*u,2*j)-v,1.f,a.range);
            t.add(at(2*u+2*j,2*j-2*u)-v,.86f,a.range);
            t.add(at(4*u,4*j)-v,.73f,a.range);
            t.add(at(4*u+2*j,4*j-2*u)-v,.62f,a.range);
            t.add(at(4*u-2*j,4*j+2*u)-v,.62f,a.range);
        }
        float inv=1.f/t.weight,delta=t.sum*inv;
        float variance=fmaxf(0.f,t.square*inv-delta*delta);
        float r=b-v-delta;
        float detail=a.detail*r*rsqrtf(variance+.28f*r*r+a.noise*a.noise);
        float mix=fminf(.46f,a.detail*.012f);
        q+=(127.5f-q)*mix+detail;
    }
    output[base+y*w+x]=__float2uint_rn(fminf(255.f,fmaxf(0.f,q)));
}
void apply(Gpu<unsigned char>& gray,int w,int h,int views,const Options& o,int level){
    if(level<o.detail_min || level>o.detail_max || (!o.shadow && !o.detail && !o.detail_blur))return;
    Gpu<unsigned char> tmp(gray.n);
    Settings a{o.shadow,o.detail,o.detail_noise,1.f/(o.detail_range*o.detail_range),o.detail_blur};
    transform<<<dim3(ceildiv(w,32),ceildiv(h,8),views),dim3(32,8)>>>(gray.p,tmp.p,w,h,a);
    std::swap(gray.p,tmp.p);std::swap(gray.n,tmp.n);
}
}
