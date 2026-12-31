// Estimate independent small sensor translations from photographs. Depth is
// used to nominate corresponding patches and to predict a warp. Eliminating
// the unknown 3D location leaves a single epipolar equation per pair.
// Calibration for rendering is read separately from the original cameras.
namespace rectification {
struct Input {
    const Camera* cams;
    const int* peers;
    Channel<false> z;
    Channel<true> weight;
    const char2* slopes;
    int w,h,iw,ih,step,ncheck,checks,samples;
    float score,contrast;
    const Plane* pilot=nullptr;
};
struct Row {
    float4 h;
    float z,weight;
    int k,view;
    float4 xy;
};
struct View {
    float2 p,u,v;
    __device__ float2 location(float x,float y)const{
        return {p.x+u.x*x+v.x*y,p.y+u.y*x+v.y*y};
    }
};
__device__ float2 grad(Camera c,V p,V t){
    V d=c.rotate(t);
    float r=1.f/p.z;
    return {c.fx*(d.x-p.x*d.z*r)*r,c.fy*(d.y-p.y*d.z*r)*r};
}
__device__ View frame(Camera c,V X,V u,V v){
    V x=c.camera(X);
    V s=c.project(X);
    return {{s.x,s.y},grad(c,x,u),grad(c,x,v)};
}
__device__ float sum(float x){
    #pragma unroll
    for(int k=16;k>0;k>>=1)x+=__shfl_xor_sync(~0u,x,k);
    return x;
}
__device__ float get(float low,float high,int i){
    float a=__shfl_sync(~0u,low,i&31);
    float b=__shfl_sync(~0u,high,i&31);
    return i<32?a:b;
}
__device__ float fetch(View a,int view,int index,float x,float y){
    float2 p=a.location(index%7-3+x,index/7-3+y);
    return 255.f*texel(view,p.x,p.y);
}
__global__ void equations(Input a,Row* output){
    int lane=threadIdx.x&31,idx=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(idx>=a.samples)return;
    int i=blockIdx.y,id=i*a.samples+idx;
    unsigned random=mix(id+837961u);
    int pixel=int((uint64_t(random)*uint32_t(a.w*a.h))>>32);
    int ix=pixel%a.w,iy=pixel/a.w,at=(i*a.h+iy)*a.w+ix;
    float z;
    if(a.pilot){
        Plane p=a.pilot[at];
        if(!(p.r>1.e-5f && p.score>.46f))return;
        z=1.f/p.r;
    }else z=a.z[at];
    if(z<=.01f || (a.weight&&a.weight[at]<.45f))return;
    float x=(ix+.5f)*a.step,y=(iy+.5f)*a.step;
    if(x<12 || x>=a.iw-12 || y<12 || y>=a.ih-12)return;
    Camera first=a.cams[i];
    float dx,dy;
    if(a.pilot){
        Plane p=a.pilot[at];
        dx=p.dx*z*first.fx;dy=p.dy*z*first.fy;
    }else{
        char2 code=a.slopes[at];
        dx=code.x*abs(int(code.x))*(1.f/2048.f);
        dy=code.y*abs(int(code.y))*(1.f/2048.f);
    }
    V n=first.unrotate({-dx,-dy,-1.f+dx*(x-first.cx)/first.fx+dy*(y-first.cy)/first.fy}).unit();
    V X=first.world(x,y,z);
    V ray=(first.center-X).unit();
    if(n.dot(ray)<.40f)return;
    int k=-1,j=-1;
    float size=0.f;
    random=mix(random+3119u);
    int from=int(random%unsigned(a.checks));
    #pragma unroll 1
    for(int t=0;t<min(8,a.checks);t++){
        int slot=(from+t)%a.checks;
        int key=i*a.ncheck+slot;
        Camera b=a.cams[a.peers[key]];
        V p=b.project(X);
        if(p.z<=.05f||p.x<12||p.x>=a.iw-12||p.y<12||p.y>=a.ih-12)continue;
        V v=(b.center-X).unit();
        float dot=v.dot(ray);
        if(dot<.92f||dot>.9986f||n.dot(v)<.38f)continue;
        int off=(a.peers[key]*a.h+int(p.y/a.step))*a.w+int(p.x/a.step);
        float other=a.pilot?1.f/a.pilot[off].r:a.z[off];
        if(other>0 && fabsf(other-p.z)>.015f*p.z)continue;
        float ratio=(p.z*first.fx)/(z*b.fx);
        if(ratio<.6f||ratio>1.67f)continue;
        k=key;j=a.peers[k];size=.5f*(z/first.fx+p.z/b.fx);
        break;
    }
    if(k<0)return;
    Camera second=a.cams[j];
    V u=n.cross(first.ry).unit()*size;
    V v=n.cross(u);
    View A=frame(first,X,u,v);
    View B=frame(second,X,u,v);
    int center=lane<25?8+7*(lane/5)+lane%5:8;
    float sx=0,sy=0,score=0,structure=0,contrast=0;
    #pragma unroll 1
    for(int step=0;step<5;step++){
        float x0=fetch(A,i,lane,-.5f*sx,-.5f*sy);
        float y0=fetch(B,j,lane,.5f*sx,.5f*sy);
        float x1=lane<17?fetch(A,i,lane+32,-.5f*sx,-.5f*sy):0.f;
        float y1=lane<17?fetch(B,j,lane+32,.5f*sx,.5f*sy):0.f;
        float va=get(x0,x1,center),vb=get(y0,y1,center);
        float mask=float(lane<25);
        float ca=va-.04f*sum(va*mask),cb=vb-.04f*sum(vb*mask);
        float a2=.04f*sum(ca*ca*mask),b2=.04f*sum(cb*cb*mask);
        contrast=fminf(a2,b2);
        if(contrast<4.f)return;
        float ra=rsqrtf(a2),rb=rsqrtf(b2);
        float diff=(ca*ra-cb*rb)*mask;
        float L=.25f*(x0*ra+y0*rb),H=.25f*(x1*ra+y1*rb);
        float gx=get(L,H,center+1)-get(L,H,center-1);
        float gy=get(L,H,center+7)-get(L,H,center-7);
        gx=(gx-.04f*sum(gx*mask))*mask;
        gy=(gy-.04f*sum(gy*mask))*mask;
        float xx=sum(gx*gx),xy=sum(gx*gy),yy=sum(gy*gy);
        float det=xx*yy-xy*xy;
        float trace=xx+yy;
        if(det<.0002f)return;
        if(step==4){
            score=1.f-.02f*sum(diff*diff);
            structure=det/(trace*trace);
            if(trace<1.3f)return;
            break;
        }
        float bx=sum(diff*gx),by=sum(diff*gy);
        sx+=fminf(1.35f,fmaxf(-1.35f,.82f*(yy*bx-xy*by)/det));
        sy+=fminf(1.35f,fmaxf(-1.35f,.82f*(xx*by-xy*bx)/det));
    }
    if(lane || !(contrast>a.contrast*a.contrast && structure>.036f && score>a.score && sx*sx+sy*sy<10.f))return;
    float2 aa=A.location(-.5f*sx,-.5f*sy);
    float2 bb=B.location(.5f*sx,.5f*sy);
    V r1=first.ray(aa.x,aa.y),r2=second.ray(bb.x,bb.y);
    V base=second.center-first.center;
    V s1=r2.cross(base),s2=base.cross(r1);
    float ha=s1.dot(first.rx)/first.fx,hb=s1.dot(first.ry)/first.fy;
    float hc=s2.dot(second.rx)/second.fx,hd=s2.dot(second.ry)/second.fy;
    float h2=.5f*(ha*ha+hb*hb+hc*hc+hd*hd);
    if(!(h2>1.e-16f))return;
    float D=rsqrtf(h2);
    float obs=D*r1.dot(s1);
    if(!(fabsf(obs)<3.f))return;
    float w=fminf(1.f,9.f*structure)*fminf(1.f,.32f+.82f*(score-a.score)/(1.f-a.score));
    float4 pts={(aa.x-first.cx)/first.fx,(aa.y-first.cy)/first.fy,
                (bb.x-second.cx)/second.fx,(bb.y-second.cy)/second.fy};
    output[id]={{ha*D,hb*D,hc*D,hd*D},obs,w,k,i,pts};
}
struct Block {
    double xx=0.,xy=0.,yx=0.,yy=0.;
    void add(double a,double b,double c,double d,double w){
        xx+=w*a*c;xy+=w*a*d;yx+=w*b*c;yy+=w*b*d;
    }
};
struct Point{double x=0.,y=0.;};
struct Link{int id,k;bool transpose;};
// The normal matrix has only four entries per pair of cameras on the
// source graph. Bidirectional sweeps of 2x2 solves need no dense matrix.
void solve(Scene& s,Data& data,const Options& o,Record& rec,vector<Row>& eqs){
    int n=s.n();
    vector<vector<Link>> links(n);
    for(int i=0;i<n;i++)for(int k=i*o.ncheck;k<(i+1)*o.ncheck;k++){
        int j=s.sources[k];
        links[i].push_back({j,k,false});links[j].push_back({i,k,true});
    }
    eqs.erase(std::remove_if(eqs.begin(),eqs.end(),[](const Row& r){return !(r.weight>0.f);}),eqs.end());
    rec.metric("rectify_rows",eqs.size());
    if(eqs.size()<size_t(2*n))return;
    vector<Point> bias(n);
    auto error=[&](const Row& e){
        Point a=bias[e.view],b=bias[s.sources[e.k]];
        auto h=e.h;
        return e.z-a.x*h.x-a.y*h.y-b.x*h.z-b.y*h.w;
    };
    auto median=[&](){
        vector<double> errors;
        errors.reserve(eqs.size());
        for(auto& e:eqs)errors.push_back(std::abs(error(e)));
        auto m=errors.begin()+errors.size()/2;
        std::nth_element(errors.begin(),m,errors.end());
        return *m;
    };
    rec.metric("rectify_before",median());
    for(int pass=0;pass<6;++pass){
        double band=o.rectify_band*std::max(1.,3.4-pass*.76);
        vector<Block> diagonal(n),edges(s.sources.size());
        vector<Point> rhs(n);
        for(const Row& obs:eqs){
            int i=obs.view,j=s.sources[obs.k];
            auto a=obs.h;
            double residual=error(obs)/band;
            double w=obs.weight/(1.+residual*residual);
            diagonal[i].add(a.x,a.y,a.x,a.y,w);
            diagonal[j].add(a.z,a.w,a.z,a.w,w);
            edges[obs.k].add(a.x,a.y,a.z,a.w,w);
            rhs[i].x+=w*obs.z*a.x;rhs[i].y+=w*obs.z*a.y;
            rhs[j].x+=w*obs.z*a.z;rhs[j].y+=w*obs.z*a.w;
        }
        for(int turn=0;turn<20;++turn)for(int pos=0;pos<n;++pos){
            int i=turn%2?n-pos-1:pos;
            auto b=rhs[i];
            for(const Link& link:links[i]){
                Block e=edges[link.k];
                if(link.transpose)std::swap(e.xy,e.yx);
                Point d=bias[link.id];
                b.x-=e.xx*d.x+e.xy*d.y;
                b.y-=e.yx*d.x+e.yy*d.y;
            }
            auto a=diagonal[i];
            a.xx+=o.rectify_prior;a.yy+=o.rectify_prior;
            double inv=1./(a.xx*a.yy-a.xy*a.xy);
            bias[i]={(a.yy*b.x-a.xy*b.y)*inv,(a.xx*b.y-a.xy*b.x)*inv};
        }
    }
    rec.metric("rectify_after",median());
    double total=0,maxdist=0;
    for(int i=0;i<n;i++){
        Point b=bias[i];
        double norm=std::sqrt(b.x*b.x+b.y*b.y);
        require(std::isfinite(norm),"Invalid camera correction");
        float g=o.rectify*std::min(1.,o.rectify_limit/std::max(1.e-10,norm));
        s.cams[i].cx+=float(g*b.x);s.cams[i].cy+=float(g*b.y);
        total+=g*g*norm*norm;maxdist=std::max(maxdist,g*norm);
    }
    data.cams.upload(s.cams.data());
    rec.metric("rectify_rms",std::sqrt(total/(2*n)));
    rec.metric("rectify_max",maxdist);
}
}
void rectify(Scene& s,Data& data,const Options& o,Record& rec){
    using namespace rectification;
    Timer t;
    int samples=std::min(o.rectify_samples,std::max(256,1600000/s.n()));
    size_t count=size_t(samples)*s.n();
    require(count<INT_MAX,"Too many calibration pairs");
    vector<Row> rows(count);
    {
        Depth pilot;
        Options p=o;
        p.scale=o.rectify_step;
        p.subpixel_batch=0;p.retain=0;p.dense=0;p.save_stereo=false;
        p.derive_planes=std::max(1,4/int(p.scale));
        p.mid=std::min(o.mid,3);p.fine=std::min(o.fine,1);
        p.tolerance=std::max(p.tolerance,.0055f);
        p.votes=1;p.photo=.4f;
        Record stage;
        match(s,data,pilot,p,stage);
        derive_planes(s,data,pilot,p,stage);
        rec.stage("rectify_stereo",t);
        Input a{data.cams.p,data.sources.p,pilot.values(),pilot.weights(),pilot.compact_slope.p,
                pilot.w,pilot.h,s.w,s.h,pilot.step,o.ncheck,std::min(o.rectify_sources,o.ncheck),
                samples,o.rectify_ncc,o.rectify_contrast};
        Gpu<Row> result(count);result.zero();
        Tex tex;make_texture(tex,data,1,true);
        equations<<<dim3(ceildiv(samples,4),s.n()),128>>>(a,result.p);
        result.download(rows.data());
    }
    rec.stage("rectify_match",t);
    solve(s,data,o,rec,rows);
    rec.stage("rectify_solve",t);
}
