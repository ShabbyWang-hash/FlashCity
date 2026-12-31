// Optional constraint for a level street capture. Estimate elevation from
// independently validated, descending stereo rays. Revisit only unobserved
// or consistent pixels and only with the candidate induced by that plane.
// No supplied height, map, scene dimensions or ground truth is involved.
struct Floor {
    V up;
    float origin,step,ground,min_cos,min_score,weight;
    int mode;
};
constexpr int HIST=4096;
__global__ void heights(Level l,const float* depth,const float* weight,Floor f,unsigned* histogram) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    float d=depth[i];
    if(!(d>0 && weight[i]>0))return;
    Camera c=l.cams[v];
    V ray=c.ray((x+.5f)*l.step,(y+.5f)*l.step);
    float cosine=-ray.dot(f.up);
    if(cosine<f.min_cos) return;
    float drop=f.origin-f.up.dot(c.center)+cosine*d;
    float bin=drop/f.step;
    if(bin>=1.f && bin<HIST)atomicAdd(histogram+int(bin),1u);
}
template<bool experimental>
__global__ void rescore_floor(Level l,float* depth,float* weight,Floor f){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    Camera c=l.cams[v];
    float u=(x+.5f)*l.step,t=(y+.5f)*l.step;
    V ray=c.ray(u,t);
    float cosine=-ray.dot(f.up), height=f.up.dot(c.center)-f.ground;
    if(cosine<f.min_cos || height<=0)return;
    float d=height/cosine;
    if(d>=1.f/l.rlow||d<=1.f/l.rhigh)return;
    float z=depth[i];
    bool near=z>0 && fabsf(cosine*z-height)<.055f*height;
    if(z>0 && !near && (z<d || f.mode<3))return;
    if(near && f.mode==1){
        depth[i]=d;
        return;
    }
    float r=1.f/height;
    Plane plane{cosine*r,-r*f.up.dot(c.rx)/c.fx,-r*f.up.dot(c.ry)/c.fy,-1};
    Photo<experimental> ref;
    ref.init(l,u,t,v);
    float score=ref.score(l,plane,v);
    if(!near && score<f.min_score)return;
    float w=f.weight*fminf(2.5f,.2f+score);
    if(near)w=fmaxf(w,weight[i]);
    if(w>0){
        depth[i]=d;
        weight[i]=w;
    }
}
template<bool experimental>
void ground_level(const Scene& s,Data& data,Depth& depth,const Options& o,Level l,Record& rec){
    Timer t;
    V up=s.up;
    float sign=0;
    for(auto& c:s.cams)sign+=c.ry.dot(up);
    if(sign>0.f)up=up*(-1.f);
    vector<float> centers;
    for(auto& c:s.cams)centers.push_back(c.center.dot(up));
    std::sort(centers.begin(),centers.end());
    float ref=centers[centers.size()/2];
    require(up.norm2()>.99f && centers[centers.size()*9/10]-centers[centers.size()/10]<o.pitch,
          "Ground constraint requires a level capture. Omit --ground.");
    Floor f{up,ref,o.pitch/32,0,o.ground_cos,o.ground_threshold,o.ground_weight,o.ground};
    dim3 block(32,8),grid(ceildiv(l.w,32),ceildiv(l.h,8),s.n());
    Gpu<unsigned> histogram(HIST);histogram.zero();
    heights<<<grid,block>>>(l,depth.z.p,depth.conf.p,f,histogram.p);
    vector<unsigned> bins(HIST);histogram.download(bins.data());
    unsigned best=0; float distance=0.f;
    for(int i=4;i<HIST-4;++i){
        unsigned total=0;
        float pos=0;
        for(int j=i-3;j<=i+3;++j){
            total+=bins[j];
            pos+=(j+.5f)*bins[j];
        }
        if(total>best){best=total;distance=f.step*pos/total;}
    }
    require(best>100,"Insufficient stereo support for a ground plane");
    f.ground=ref-distance;depth.floor=f.ground;depth.vertical=up;
    rec.metric("ground_votes",best);
    rec.metric("ground_distance",distance);
    Tex tex;
    make_texture(tex,data,l.step/2,o.color);
    rescore_floor<experimental><<<grid,block>>>(l,depth.z.p,depth.conf.p,f);
    rec.stage("ground",t);
}
