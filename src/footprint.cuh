// Estimate a representative reconstruction pitch in units of camera pixels.
// Each view contributes one quantile at a time. The denominator is the
// focal length before image downsampling. This keeps a precision sweep at
// different photo resolutions comparable in world space.
namespace footprint {
constexpr int bins=512;
__global__ void collect(Channel<false> z,Channel<true> wgt,int w,int h,float start,float step,
                        unsigned* result){
    int j=blockIdx.y;
    __shared__ unsigned hist[bins];
    hist[threadIdx.x]=0;hist[threadIdx.x+256]=0;
    __syncthreads();
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    for(;p<w*h;p+=blockDim.x*gridDim.x){
        int id=j*w*h+p;
        float value=z[id];
        if(value<=0.f)continue;
        int k=int((value-start)*step);
        if(unsigned(k)>=bins)continue;
        int x=p%w,y=p/w;
        unsigned central=(abs(x*2-w)*2<w && abs(y*2-h)*2<h)?3u:1u;
        unsigned weight=wgt?__float2uint_rn(8.f*fminf(1.f,wgt[id])):8u;
        atomicAdd(hist+k,weight*central);
    }
    __syncthreads();
    for(int k=threadIdx.x;k<bins;k+=256)if(hist[k])atomicAdd(result+j*bins+k,hist[k]);
}
void resolve(const Data& data,const Depth& z,const Scene& s,Options& o,Record& rec){
    Timer t;
    vector<unsigned> cpu(size_t(data.n)*bins,0);
    Gpu<unsigned> hist(cpu.size());hist.zero();
    float step=(o.zmax-o.zmin)/bins;
    collect<<<dim3(32,data.n),256>>>(z.values(),z.weights(),z.w,z.h,o.zmin,1.f/step,hist.p);
    hist.download(cpu.data());
    auto quantile=[](vector<float>& a,float q){
        int k=int(q*(a.size()-1));
        std::nth_element(a.begin(),a.begin()+k,a.end());
        return a[k];
    };
    vector<float> views,meters,center;
    for(int j=0;j<data.n;++j){
        auto h=cpu.data()+size_t(j)*bins;
        for(int k=1;k<bins;++k)h[k]+=h[k-1];
        if(h[bins-1]<unsigned(z.w*z.h/16))continue;
        auto dist=[&](float q){
            unsigned target=std::max(1u,unsigned(q*h[bins-1]));
            auto it=std::lower_bound(h,h+bins,target);
            return o.zmin+(float(it-h)+.5f)*step;
        };
        float focal=std::sqrt(s.cams[j].fx*s.cams[j].fy*s.original_w/float(s.w)*s.original_h/float(s.h));
        float distance=dist(o.sample_depth);
        center.push_back(dist(.5f));
        views.push_back(distance);
        meters.push_back(distance/focal);
    }
    require(!views.empty(),"No depth measurements to estimate the sampling pitch");
    rec.metric("pitch_cameras",views.size());
    rec.metric("depth_median",quantile(center,.5f));
    rec.metric("depth_p10",quantile(center,.1f));
    rec.metric("depth_p90",quantile(center,.9f));
    rec.metric("depth_representative",quantile(views,o.sample_views));
    float footprint=quantile(meters,o.sample_views);
    rec.metric("pitch_unit",footprint);
    if(o.sample_pixels>0.f){
        float ratio=std::clamp(o.sample_pixels*footprint/o.pitch,o.sample_min,o.sample_max);
        o.voxel*=ratio;o.pitch*=ratio;o.trunc*=ratio;o.splat_trunc*=ratio;
        o.length_unit*=std::pow(ratio,o.sample_falloff);
    }
    rec.metric("pitch_selected",o.pitch);
    rec.stage("sample_scale",t);
}
}
