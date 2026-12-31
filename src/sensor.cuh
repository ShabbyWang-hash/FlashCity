// Estimate a subpixel ray correction without any scanner data or sparse tracks.
// A correspondence contributes a scalar epipolar equation. Solve the small
// coupled systems by reweighting the directed constraints of each camera.
// All sums use fixed-size groups and a fixed reduction order. The calibrated
// benchmark frame and the original rendering cameras stay unchanged.
namespace warpfit {
using rectification::Row;
struct Coeff {
    float a[8];
    __device__ float2 shift(float x,float y)const{
        float b=x*a[6]+y*a[7];
        return {a[0]+y*a[2]+x*(a[4]+b),a[1]+y*a[3]+x*a[5]+y*b};
    }
};
struct Stats {float count,loss,absolute;};
template<int K> struct Block {
    static constexpr int length=K*(K+1)/2+K+3;
    float v[length];
};
constexpr int threads=128;
template<int K>
__global__ void scatter(const Row* rows,int ns,const int* peers,const Coeff* param,
                    float cut,Block<K>* groups){
    int i=blockIdx.y,id=blockIdx.x*threads+threadIdx.x;
    constexpr int L=Block<K>::length;
    Block<K> m{};
    if(id<ns){
        Row e=rows[i*ns+id];
        if(e.weight>0){
            auto h=e.h,u=e.xy;
            float2 peer=param[peers[e.k]].shift(u.z,u.w);
            float2 ref=param[i].shift(u.x,u.y);
            float t=e.z-h.z*peer.x-h.w*peer.y;
            float d=t-h.x*ref.x-h.y*ref.y;
            float w=e.weight/(1.f+d*d/(cut*cut));
            float rho=u.x*h.x+u.y*h.y;
            float J[8]={h.x,h.y,u.y*h.x,u.y*h.y,u.x*h.x,u.x*h.y,u.x*rho,u.y*rho};
            int slot=0;
            #pragma unroll
            for(int k=0;k<K;k++){
                #pragma unroll
                for(int l=0;l<=k;l++)m.v[slot++]=w*J[k]*J[l];
                m.v[slot++]=w*J[k]*t;
            }
            m.v[L-3]=1.f;
            m.v[L-2]=fminf(1.f,d*d);
            m.v[L-1]=fabsf(d);
        }
    }
    int lane=threadIdx.x&31,warp=threadIdx.x/32;
    __shared__ float sm[threads/32][L];
    #pragma unroll
    for(int k=0;k<L;k++){
        float x=m.v[k];
        #pragma unroll
        for(int off=16;off;off/=2)x+=__shfl_down_sync(0xffffffff,x,off);
        if(!lane)sm[warp][k]=x;
    }
    __syncthreads();
    if(threadIdx.x<L){
        float x=0;
        #pragma unroll
        for(int w=0;w<threads/32;w++)x+=sm[w][threadIdx.x];
        groups[i*gridDim.x+blockIdx.x].v[threadIdx.x]=x;
    }
}
template<int K>
__global__ void update(const Block<K>* group,int count,const Coeff* p,Coeff* dest,
                       float prior,Stats* stat){
    int i=blockIdx.x;
    constexpr int L=Block<K>::length;
    __shared__ float m[L];
    if(threadIdx.x<L){
        float z=0;
        for(int g=0;g<count;g++)z+=group[i*count+g].v[threadIdx.x];
        m[threadIdx.x]=z;
    }
    __syncthreads();
    if(threadIdx.x)return;
    stat[i]={m[L-3],m[L-2],m[L-1]};
    float a[K][K],b[K];
    int slot=0;
    #pragma unroll
    for(int k=0;k<K;k++){
        #pragma unroll
        for(int l=0;l<=k;l++){
            float r=m[slot++]+(k==l?prior:0.f);
            #pragma unroll
            for(int j=0;j<l;j++)r-=a[k][j]*a[l][j];
            a[k][l]=k==l?sqrtf(fmaxf(.01f,r)):r/a[l][l];
        }
        float w=m[slot++];
        #pragma unroll
        for(int j=0;j<k;j++)w-=a[k][j]*b[j];
        b[k]=w/a[k][k];
    }
    Coeff q{};
    #pragma unroll
    for(int k=K-1;k>=0;k--){
        float w=b[k];
        #pragma unroll
        for(int l=k+1;l<K;l++)w-=a[l][k]*b[l];
        b[k]=w/a[k][k];
        q.a[k]=.91f*b[k]+.09f*p[i].a[k];
    }
    dest[i]=q;
}
template<int K>
void solve(int n,int ns,const Row* rows,const int* peers,const Options& o,Gpu<Coeff>& p,Record& rec){
    Gpu<Coeff> x(n);p.zero();
    Gpu<Stats> stat(n*2);
    int groups=ceildiv(ns,threads);
    Gpu<Block<K>> temp(n*groups);
    for(int k=0;k<=o.sensor_rounds;k++){
        float band=o.rectify_band*(k==0?3.f:k==1?2.f:k==2?1.4f:1.f);
        scatter<K><<<dim3(groups,n),threads>>>(rows,ns,peers,p.p,band,temp.p);
        update<K><<<n,64>>>(temp.p,groups,p.p,x.p,o.rectify_prior,stat.p+(k>0?n:0));
        if(k<o.sensor_rounds)std::swap(p.p,x.p);
    }
    vector<Stats> rr(2*n);stat.download(rr.data());
    vector<Coeff> q(n);p.download(q.data());
    double count=0,before=0,after=0,d2=0;
    for(int i=0;i<n;i++){
        count+=rr[i].count;before+=rr[i].loss;after+=rr[i+n].loss;
        for(float z:q[i].a)require(std::isfinite(z),"Unstable image correction");
        d2+=q[i].a[0]*q[i].a[0]+q[i].a[1]*q[i].a[1];
    }
    rec.metric("sensor_count",count);
    rec.metric("sensor_rms",std::sqrt(d2/(2*n)));
    rec.metric("sensor_before",std::sqrt(before/std::max(count,1.)));
    rec.metric("sensor_after",std::sqrt(after/std::max(count,1.)));
}
__device__ void catmull(float x,float* a){
    float y=1.f-x;
    a[0]=-.5f*x*y*y;
    a[1]=1.f-x*x*(2.5f-1.5f*x);
    a[2]=1.f-y*y*(2.5f-1.5f*y);
    a[3]=-.5f*y*x*x;
}
__global__ void resample(int w,int h,const Camera* cams,const Coeff* p,
                    const unsigned char* rgb,unsigned char* dst,float weight,float limit){
    int i=blockIdx.z,x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    auto c=cams[i];
    float2 d=p[i].shift((x+.5f-c.cx)/c.fx,(y+.5f-c.cy)/c.fy);
    float amp=weight*fminf(1.f,limit*rsqrtf(d.x*d.x+d.y*d.y+1.e-12f));
    float dx=d.x*amp,dy=d.y*amp;
    int a=__float2int_rd(dx),b=__float2int_rd(dy);
    float wx[4],wy[4];catmull(dx-a,wx);catmull(dy-b,wy);
    float r=0,g=0,z=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int t=(i*h+min(h-1,max(0,y+b+j-1)))*w;
        #pragma unroll
        for(int k=0;k<4;k++){
            int u=t+min(w-1,max(0,x+a+k-1));
            float wt=wx[k]*wy[j];
            const unsigned char* e=rgb+3ull*u;
            r+=wt*e[0];g+=wt*e[1];z+=wt*e[2];
        }
    }
    auto pixel=dst+3ull*((i*h+y)*w+x);
    pixel[0]=__float2int_rn(fminf(255.f,fmaxf(0.f,r)));
    pixel[1]=__float2int_rn(fminf(255.f,fmaxf(0.f,g)));
    pixel[2]=__float2int_rn(fminf(255.f,fmaxf(0.f,z)));
}
void adjust(const Scene& s,Data& data,Level l,const Plane* map,const Options& o,Record& rec){
    Timer t;
    int n=s.n();
    int count=std::min(o.rectify_samples,std::max(128,2250000/n));
    require(data.rgb_step==1 && data.n==n && 3ull*n*s.w*s.h==data.rgb.n && data.rgb.n/3<INT_MAX,
            "Image adjustment needs all fine reference pixels");
    Gpu<Coeff> result(n);
    {
        Gpu<Row> rows(size_t(n)*count);rows.zero();
        rectification::Input a{data.cams.p,data.sources.p,{nullptr,false},{nullptr,false},nullptr,
            l.w,l.h,s.w,s.h,l.step,o.ncheck,std::min(o.rectify_sources,o.ncheck),
            count,o.rectify_ncc,o.rectify_contrast,map};
        {
            Tex full;make_texture(full,data,1,true);
            rectification::equations<<<dim3(ceildiv(count,4),n),128>>>(a,rows.p);
            GPU(cudaGetLastError());
        }
        rec.stage("sensor_observe",t);
        if(o.sensor_dim==2)solve<2>(n,count,rows.p,data.sources.p,o,result,rec);
        if(o.sensor_dim==4)solve<4>(n,count,rows.p,data.sources.p,o,result,rec);
        if(o.sensor_dim==6)solve<6>(n,count,rows.p,data.sources.p,o,result,rec);
        if(o.sensor_dim==8)solve<8>(n,count,rows.p,data.sources.p,o,result,rec);
        rec.stage("sensor_solve",t);
    }
    Gpu<unsigned char> fresh(data.rgb.n);
    resample<<<dim3(ceildiv(s.w,32),ceildiv(s.h,8),n),dim3(32,8)>>>(s.w,s.h,data.cams.p,
        result.p,data.rgb.p,fresh.p,o.sensor_weight,o.rectify_limit);
    GPU(cudaGetLastError());std::swap(data.rgb.p,fresh.p);
    rec.stage("sensor_rectify",t);
}
}
