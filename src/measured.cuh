// Estimate useful overlap from the first inverse-depth maps. Each camera
// pair is scored on a stratified grid. Subtract likely occlusions, favor
// usable stereo baselines and count support at two noise scales. Testing
// every pair here lets a missed edge enter the next matching pass.
namespace measured {
__global__ void weigh(Level l,const Plane* map,int n,float angle,float tolerance,float* values){
    int a=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
    Camera ref=l.cams[a],peer=l.cams[b];
    float score=0;
    if(a!=b){
        int x=min(l.w-1,int(((t%16)+.5f)*l.w/16));
        int y=min(l.h-1,int(((t/16)+.5f)*l.h/8));
        Plane p=map[l.index(a,x,y)];
        float z=1.f/p.r;
        float u=(x+.5f)*l.step,v=(y+.5f)*l.step;
        V point=ref.world(u,v,z);
        V q=peer.project(point);
        if(p.r>l.rlow && p.r<l.rhigh && q.z>.25f*z && q.z<z*3.f &&
           q.x>1 && q.x<l.iw-1 && q.y>1 && q.y<l.ih-1){
            float cosine=(ref.center-point).unit().dot((peer.center-point).unit());
            float sine=sqrtf(fmaxf(0.f,1.f-cosine*cosine));
            int i=int(q.x/l.step),j=int(q.y/l.step);
            Plane r=map[l.index(b,i,j)];
            float err=q.z*r.at(q.x-(i+.5f)*l.step,q.y-(j+.5f)*l.step)-1.f;
            float d=err/tolerance;
            float reference=.14f+.86f*fminf(1.f,fmaxf(0.f,1.25f*p.score));
            float support=1.f/(1.f+d*d);
            float broad=1.f/(1.f+.046f*d*d);
            float geometry=.14f+.27f*broad+.59f*support;
            float scale=fminf(z/q.z,q.z/z);
            float w=sine/angle;
            float par=fminf(1.f,w)*fminf(1.f,1.25f/fmaxf(.01f,w));
            score=reference*geometry*scale*par*fmaxf(0.f,cosine);
        }
    }
    __shared__ float sum[128];
    sum[t]=score;
    for(int k=64;k;k>>=1){
        __syncthreads();
        if(t<k)sum[t]+=sum[t+k];
    }
    if(t==0)values[a*n+b]=sum[0];
}
void reroute(Scene& s,Data& data,Level l,const Gpu<Plane>& planes,Gpu<Warp>& warps,
             Gpu<unsigned char>& local,const Options& o,Record& rec){
    Timer t;
    int n=s.n();
    require(n<=4096 && planes.n==size_t(l.w)*l.h*n,"Measured view graph too large");
    Gpu<float> g(size_t(n)*n);
    vector<float> matrix(g.n);
    l.cams=data.cams.p;
    weigh<<<dim3(n,n),128>>>(l,planes.p,n,o.parallax,o.tolerance*(.3f*l.step+.8f),g.p);
    g.download(matrix.data());
    int novel=0;
    #pragma omp parallel for num_threads(o.threads) reduction(+:novel)
    for(int i=0;i<n;i++){
        vector<std::pair<float,int>> scores;
        float peak=0.f;
        for(int j=0;j<n;j++)peak=std::max(peak,matrix[i*n+j]);
        for(int j=0;j<n;j++)if(i!=j){
            float value=matrix[i*n+j]+o.pair_mutual*matrix[j*n+i];
            float est=value/(std::max(1.f,peak)*(1.f+o.pair_mutual));
            float fallback=candidate_weight(s.cams[i],s.cams[j],s.median[i],s.w,s.h,o.parallax);
            scores.emplace_back(-(o.pair_measured*est+(1.f-o.pair_measured)*.12f*fallback),j);
        }
        std::partial_sort(scores.begin(),scores.begin()+o.ncheck,scores.end());
        auto first=s.sources.begin()+i*o.ncheck;
        for(int k=0;k<o.ncheck;k++){
            if(std::find(first,first+o.ncheck,scores[k].second)==first+o.ncheck)novel++;
        }
        for(int k=0;k<o.ncheck;k++)first[k]=scores[k].second;
    }
    rec.metric("measured_new_fraction",double(novel)/(n*o.ncheck));
    data.sources.upload(s.sources.data());
    vector<Warp> next=build_warps(s,o.ncheck);
    warps.upload(next.data());
    if(local.p){
        int nx=ceildiv(s.w,o.tile),ny=ceildiv(s.h,o.tile);
        choose<<<dim3(nx,ny,n),64>>>(data.cams.p,data.sources.p,l.median,local.p,s.w,s.h,o.ncheck,o.nsrc,
                                       o.local,o.parallax,o.tile);
    }
    rec.stage("measured_graph",t);
}
}
