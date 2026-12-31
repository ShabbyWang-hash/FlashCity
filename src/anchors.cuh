// All photographs participate in the global plane sweep, propagation and
// geometric consensus. Decide *after* this stage where to spend fine matches.
// Keep a cover of the trajectory, favoring views with repeatable evidence
// inside each cell. The selected coarse inverse-depth planes stay in the
// same pixel coordinate system, so later stages need no resampling of RGB.
namespace anchors {
__global__ void measure(Level l,const Plane* planes,float* values){
    int v=blockIdx.x,t=threadIdx.x;
    __shared__ float sums[256];
    float sum=0;
    for(int i=t;i<l.w*l.h;i+=256){
        Plane p=planes[v*l.w*l.h+i];
        if(p.r>l.rlow && p.r<l.rhigh)sum+=fmaxf(0.f,fminf(1.f,p.score));
    }
    sums[t]=sum;
    for(int k=128;k;k/=2){
        __syncthreads();
        if(t<k)sums[t]+=sums[t+k];
    }
    if(!t)values[v]=sums[0]/(l.w*l.h);
}
template<class T>
__global__ void gather(const T* input,T* output,const int* chosen,int stride){
    int v=blockIdx.y;
    for(int x=blockIdx.x*blockDim.x+threadIdx.x;x<stride;x+=blockDim.x*gridDim.x)
        output[size_t(v)*stride+x]=input[size_t(chosen[v])*stride+x];
}
template<class T>
void replace(Gpu<T>& buf,Gpu<T>& src){
    std::swap(buf.p,src.p);std::swap(buf.n,src.n);
}
template<class T>
void subset(Gpu<T>& buf,int stride,const Gpu<int>& ids){
    Gpu<T> small(size_t(stride)*ids.n);
    gather<<<dim3(std::min(384,ceildiv(stride,256)),ids.n),256>>>(buf.p,small.p,ids.p,stride);
    GPU(cudaGetLastError());
    replace(buf,small);
}
void reduce(Scene& s,Data& data,Level l,Gpu<Plane>& planes,Gpu<Warp>& warps,
            Gpu<float>& med,Gpu<unsigned char>& local,const Options& o,Record& rec){
    Timer t;
    int n=s.n(),m=std::min(n,o.refine_views);
    rec.metric("reference_input",n);
    rec.metric("reference_refine",m);
    if(n<=m)return;
    Gpu<float> values(n);
    measure<<<n,256>>>(l,planes.p,values.p);
    vector<float> support(n);
    values.download(support.data());
    vector<int> index(n);
    std::iota(index.begin(),index.end(),0);
    Options choose_options=o;choose_options.camera_budget=m;
    // Use the existing medoid cover on the measured poses, then replace
    // low-quality representatives only by an observed member of their cell.
    Scene cover;cover.cams=s.cams;cover.names=s.names;
    select_cameras(cover,index,choose_options);
    vector<int> chosen(m,-1);
    for(int i=0;i<n;i++)if(index[i]>=0)chosen[index[i]]=i;
    if(o.refine_quality>0){
        vector<PosePoint> pos;
        float range=o.view_direction*o.hint;
        for(auto& c:s.cams)pos.push_back({c.center,c.rz*range});
        vector<float> cost(n),radius(m),best(m);
        vector<int> label(n);
        for(int i=0;i<n;i++){
            int j=index[i];
            float value=j<0?1.e38f:0;
            if(j<0)for(int k=0;k<m;k++){
                float d=pos[i].distance(pos[chosen[k]]);
                if(d<value){j=k;value=d;}
            }
            label[i]=j;cost[i]=value;
            radius[j]=std::max(radius[j],value);
        }
        for(int j=0;j<m;j++)best[j]=support[chosen[j]];
        for(int i=0;i<n;i++){
            int j=label[i];
            float merit=support[i]-o.refine_quality*cost[i]/std::max(radius[j],1.e-10f);
            if(merit>best[j]){chosen[j]=i;best[j]=merit;}
        }
        std::sort(chosen.begin(),chosen.end());
    }
    rec.metric("coarse_quality_avg",std::accumulate(support.begin(),support.end(),0.)/n);
    float total=0;
    std::ofstream file(o.out/"references.tsv");
    file.exceptions(std::ios::badbit|std::ios::failbit);
    file<<"id\tname\tcoarse_score\tfine\n";
    for(int i=0;i<n;i++)file<<i<<'\t'<<s.names[i]<<'\t'<<support[i]<<'\t'
                            <<std::binary_search(chosen.begin(),chosen.end(),i)<<'\n';
    file.close();
    for(int j=0;j<m;j++){
        int k=chosen[j];require(k>=j && (j==0||k>chosen[j-1]),"Invalid fine reference");
        total+=support[k];
        if(k!=j){s.cams[j]=s.cams[k];s.names[j]=std::move(s.names[k]);}
    }
    rec.metric("coarse_quality_kept",total/m);
    s.cams.resize(m);s.names.resize(m);s.offsets.assign(m+1,0);
    pose_graph(s,o);
    Gpu<int> ids(chosen);
    subset(planes,l.w*l.h,ids);
    subset(data.rgb,3*data.cw()*data.ch(),ids);
    data.n=m;
    data.cams.resize(m);data.cams.upload(s.cams.data());
    data.sources.resize(s.sources.size());data.sources.upload(s.sources.data());
    vector<Warp> next=build_warps(s,o.ncheck);
    warps.resize(next.size());warps.upload(next.data());
    med.resize(m);med.upload(s.median.data());
    if(local.p){
        int nx=ceildiv(s.w,o.tile),ny=ceildiv(s.h,o.tile);
        local.resize(size_t(m)*nx*ny*o.nsrc);
        choose<<<dim3(nx,ny,m),64>>>(data.cams.p,data.sources.p,med.p,local.p,s.w,s.h,o.ncheck,o.nsrc,
                                      o.local,o.parallax,o.tile);
    }
    rec.stage("allocate_fine_views",t);
}
}
