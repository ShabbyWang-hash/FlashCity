// Optional calibration transfer from the supplied COLMAP reprojections.
// Read only the selected image observations. No pose, intrinsic matrix or
// 3D point is adjusted. Small sensor residuals are compensated by resampling
// the input image into the calibrated pinhole frame before stereo matching.
struct PairObservation {float x,y,u,v,w;};
static Film solve_film(const vector<PairObservation>& obs,const Options& o){
    Film out{};
    if(obs.size()<28)return out;
    int d=o.film_terms;
    double bx[10]{},by[10]{};
    for(int round=0;round<3;++round){
        double m[10][12]{};
        int stride=std::max(1,int(obs.size()/2300));
        for(size_t i=0;i<obs.size();i+=stride){
            auto p=obs[i];
            double x=p.x,y=p.y;
            double b[10]={1.,x,y,x*y,x*x-.25,y*y-.25,x*x*x,y*y*y,x*x*y,x*y*y};
            double u=p.u,v=p.v;
            for(int j=0;j<d;++j){u-=b[j]*bx[j];v-=b[j]*by[j];}
            double w=p.w/(1.+(u*u+v*v)*(round?1.25:.45));
            for(int j=0;j<d;++j){
                double t=w*b[j];
                for(int k=0;k<=j;++k)m[j][k]+=t*b[k];
                m[j][d]+=t*p.u;m[j][d+1]+=t*p.v;
            }
        }
        // Bounded ridge prior. Unconstrained edge corrections shrink to zero.
        for(int j=0;j<d;++j){
            m[j][j]+=o.film_prior*(j<1?1.:j<4?2.5:j<6?4.:7.);
            for(int k=0;k<j;++k)m[k][j]=m[j][k];
        }
        for(int j=0;j<d;++j){
            double k=1./m[j][j];
            for(int h=j;h<d+2;++h)m[j][h]*=k;
            for(int h=0;h<d;++h)if(h!=j){
                double r=m[h][j];
                for(int l=j;l<d+2;++l)m[h][l]-=m[j][l]*r;
            }
        }
        for(int j=0;j<d;++j){
            bx[j]=m[j][d];by[j]=m[j][d+1];
            out.x[j]=float(bx[j]);out.y[j]=float(by[j]);
        }
    }
    return out;
}
static void estimate_film(Scene& s,const Options& o,const std::map<int,Intr>& ks,
                          const vector<Photo>& photos,const vector<int>& views,const fs::path& dir){
    Timer clock;
    vector<const Photo*> selected(s.n());
    for(auto& p:photos)if(views[p.id]>=0)selected[views[p.id]]=&p;
    // Image observations are retrieved by point2D index, irrespective of the
    // numeric gap between sparse point identifiers.
    auto file=bytes(dir/"points3D.bin");
    auto img=bytes(dir/"images.bin");
    struct Record {V pt;float w;unsigned id;};
    vector<vector<Record>> tracks(s.n());
    Cursor b{file.data(),file.data()+file.size()};
    uint64_t points=b.read<uint64_t>();
    for(uint64_t j=0;j<points;++j){
        require(b.end-b.p>=51,"Truncated COLMAP record");
        b.p+=8;
        V pos={float(b.read<double>()),float(b.read<double>()),float(b.read<double>())};
        b.p+=3;
        float e=float(b.read<double>());
        uint64_t n=b.read<uint64_t>();
        require(n<=uint64_t(b.end-b.p)/8 && e>=0 && std::isfinite(e+pos.norm2()),"Bad track geometry");
        float w=std::min(1.f,.25f*n)/(.85f+.3f*e);
        for(uint64_t a=0;a<n;++a){
            unsigned uid=b.read<unsigned>(),id=b.read<unsigned>();
            if(uid>=views.size()||views[uid]<0||n<3||e>4.f)continue;
            int i=views[uid];
            require(id<selected[i]->nobs,"Point2D index outside observed images");
            tracks[i].push_back({pos,w,id});
        }
    }
    s.films.resize(s.n());
    size_t used=0;
    #pragma omp parallel for num_threads(std::min(o.threads,12)) schedule(dynamic,4) reduction(+:used)
    for(int i=0;i<s.n();++i){
        vector<PairObservation> obs;
        Camera c=s.cams[i];auto p=selected[i];
        auto intr=ks.at(p->model);
        float sx=float(s.w)/intr.w,sy=float(s.h)/intr.h;
        obs.reserve(tracks[i].size());
        for(auto r:tracks[i]){
            V q=c.project(r.pt);
            if(!(q.z>0&&q.x>0&&q.x<s.w&&q.y>0&&q.y<s.h))continue;
            double x,y;
            auto row=img.data()+p->data+24ull*r.id;
            std::memcpy(&x,row,8);std::memcpy(&y,row+8,8);
            float dx=(x*sx-q.x)/sx,dy=(y*sy-q.y)/sy;
            if(!(dx*dx+dy*dy<36.f))continue;
            obs.push_back({q.x*(2.f/s.w)-1.f,q.y*(2.f/s.h)-1.f,dx,dy,r.w});
        }
        used+=obs.size();
        Film a=solve_film(obs,o);
        for(int h=0;h<o.film_terms;++h){a.x[h]*=sx;a.y[h]*=sy;}
        s.films[i]=a;
    }
    require(used>0,"No usable COLMAP tracks for sensor correction");
    s.film_count=used;s.film_time=clock.elapsed();
}
