// Included inside moment::panels. A support check is evaluated before
// allocating any chart pixels. Point and area evidence use the same rays.
namespace transport {
__constant__ float upper[layout::maximum];
__device__ reach::Evidence rays(Grid g,Maps m,V p,V normal,const MomentOptions& o){
    reach::Evidence e;
    #pragma unroll 1
    for(int j=0;j<m.n;++j){
        Camera c=m.cams[j];
        V eye=c.center-p;
        float altitude=normal.dot(eye);
        if(!(altitude>0.f&&altitude*altitude>.0144f*eye.norm2()))continue;
        V q=c.project(p);
        if(!(q.z>=m.zmin&&q.z<=m.zmax&&q.x>=0&&q.y>=0&&q.x<m.iw&&q.y<m.ih))continue;
        float cosine=altitude*rsqrtf(eye.norm2());
        int x=int(q.x/m.step),y=int(q.y/m.step);
        int id=(j*m.h+y)*m.w+x;
        float z=m.z[id];
        if(!(z>m.zmin&&z<m.zmax)){e.visible+=cosine;continue;}
        V d=c.ray((x+.5f)*m.step,(y+.5f)*m.step);
        float residual=-(altitude+z*normal.dot(d))/g.dx;
        e.add(residual,cosine*sat(m.conf[id]*.85f),cosine,o.panel_sigma,o.panel_depth);
    }
    return e;
}
constexpr float units=16384.f;
__global__ void sample(Grid g,Maps m,MomentOptions o,uint2* pooled){
    int j=blockIdx.y;
    Patch f=chart[j];
    int n=f.cols*f.rows,count=min(n,o.reach_trials);
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count)return;
    // One entry in each nonempty equal-count stratum of the 2D raster.
    int low=int(int64_t(k)*n/count),high=int(int64_t(k+1)*n/count);
    unsigned h=(k+1u)*0x9e3779b9u;
    h=(h^(h>>16))*0x7feb352du;h^=h>>15;
    int i=low+int(h%unsigned(high-low));
    V pos=at(f,i%f.cols,i/f.cols,0.f)*g.dx;
    auto v=rays(g,m,pos,f.n,o);
    atomicAdd(&pooled[j].x,unsigned(rnd(v.positive()*units)));
    atomicAdd(&pooled[j].y,unsigned(rnd(v.negative()*units)));
}
void screen(Grid g,Maps m,layout::Estimate& fit,MomentOptions o,Record& rec){
    int k=fit.patches.size();
    Gpu<uint2> sums(k);sums.zero();
    sample<<<dim3(ceildiv(o.reach_trials,128),k),128>>>(g,m,o,sums.p);
    vector<uint2> pooled(k);sums.download(pooled.data());
    vector<float> bound;
    layout::Estimate keep;
    float high=0.f;
    for(int j=0;j<k;++j){
        float p=reach::agreement(pooled[j].x/units,pooled[j].y/units,o.reach_power);
        high=std::max(high,p);
        // The hitting probability and sight factor are bounded by one.
        // Bilinear interpolation also cannot exceed this upper bound.
        if(p<o.panel_core)continue;
        auto item=fit.patches[j];
        item.first=keep.cells;keep.cells+=item.cols*item.rows;
        keep.patches.push_back(item);bound.push_back(p);
    }
    rec.metric("reach_bound",high);rec.metric("reach_cells",keep.cells);
    rec.metric("reach_charts",keep.patches.size());
    if(!bound.empty())GPU(cudaMemcpyToSymbol(upper,bound.data(),bound.size()*sizeof(float)));
    fit=std::move(keep);
}
struct Rules {reach::Rule r;float visible;};
__global__ void initialize(Grid g,Maps m,MomentOptions o,const Node* contact,Rules* rules,reach::Value* output){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Patch f=chart[blockIdx.y];
    if(k>=f.rows*f.cols)return;
    int i=f.first+k;
    Node v=contact[i];
    auto e=rays(g,m,at(f,k%f.cols,k/f.cols,0.f)*g.dx,f.n,o);
    float sight=e.sight(o.panel_sight);
    reach::Rule r(v.weight,sight,e.permeability(o.panel_guard),o.reach_decay,o.reach_occlude);
    rules[i]={r,sight};
    reach::Value zero{};
    output[i]=zero.update(r,v.h,unpack(v.rgb));
}
__global__ void iterate(const Node* contact,const Rules* data,const reach::Value* src,reach::Value* dst){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Patch f=chart[blockIdx.y];
    if(k>=f.rows*f.cols)return;
    int i=f.first+k,x=k%f.cols,y=k/f.cols;
    reach::Value mean{};
    #pragma unroll
    for(int t=-1;t<=1;++t){
        #pragma unroll
        for(int s=-1;s<=1;++s){
            if((s||t)&&unsigned(x+s)<f.cols&&unsigned(y+t)<f.rows)
                mean.add(src[i+t*f.cols+s],reach::kernel(s,t));
        }
    }
    Node v=contact[i];
    dst[i]=mean.update(data[i].r,v.h,unpack(v.rgb));
}
__global__ void finish(const Rules* data,const reach::Value* src,Node* dst,float relax){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Patch f=chart[blockIdx.y];
    if(k>=f.rows*f.cols)return;
    int i=f.first+k;
    reach::Value v=src[i];
    float inv=1.f/fmaxf(v.p,1.e-7f);
    float mass=upper[blockIdx.y]*data[i].visible*v.p;
    dst[i]={mass,relax*v.d*inv,pack(v.color*inv)};
}
void propagate(Grid g,Maps m,dim3 launch,MomentOptions o,const Gpu<Node>& source,Gpu<Node>& destination){
    size_t n=source.n;
    Gpu<reach::Value> a(n),b(n);
    Gpu<Rules> rules(n);
    initialize<<<launch,128>>>(g,m,o,source.p,rules.p,a.p);
    for(int k=0;k<o.reach_steps;++k){
        iterate<<<launch,128>>>(source.p,rules.p,a.p,b.p);
        std::swap(a.p,b.p);
    }
    finish<<<launch,128>>>(rules.p,a.p,destination.p,o.panel_relax);
}
}
