// Build tracks in file order. The second pass assigns one covisibility row to
// one worker, so increments hit a short local counter array. The projected
// seeds follow file order regardless of how many workers ran the first pass.
struct Tracks {
    struct Observation { Seed point; unsigned begin, end; };
    vector<vector<Observation>> observations;
    vector<uint16_t> views;
};
void read_tracks(Scene& s,const Options& o,const vector<int>& index,const fs::path& path,const vector<Photo>& photos,const std::map<int,Intr>& ks){
    const int n=s.n();
    SparseFile file(path,o.map_tracks);
    int update=s.films.empty()?0:o.refit;
    std::unique_ptr<SparseFile> images;
    vector<const Photo*> photo;
    float scale_x=0,scale_y=0;
    if(update==2){
        images=std::make_unique<SparseFile>(path.parent_path()/"images.bin",o.map_tracks);
        photo.resize(n);
        for(auto& p:photos)if(index[p.id]>=0)photo.at(index[p.id])=&p;
        scale_x=float(s.w)/ks.begin()->second.w;scale_y=float(s.h)/ks.begin()->second.h;
    }
    Cursor b{file.data(),file.data()+file.size()};
    uint64_t total=b.read<uint64_t>();
    require(total>0,"No sparse points. Use --pose-only with a suitable --hint, --zmin and --zmax.");
    require(total<=(file.size()-8)/51,"Truncated points3D.bin");
    // One sequential scan to locate shard boundaries in a stream with
    // variable length records. Bound the work before dereferencing a track.
    int jobs=std::min<int>(o.track_threads?o.track_threads:std::min(8,o.threads),total);
    int count=std::min<uint64_t>(jobs*2,total/40000+1);
    vector<size_t> offsets(count+1);
    vector<Tracks> groups(count);
    for(int j=0;j<count;++j){
        offsets[j]=b.p-file.data();
        for(uint64_t i=total*j/count;i<total*(j+1)/count;++i){
            if(b.end-b.p<51)throw std::runtime_error("Truncated points3D.bin");
            b.p+=43;
            uint64_t size=b.read<uint64_t>();
            require(size<=uint64_t(b.end-b.p)/8,"Truncated points3D.bin");
            b.p+=8*size;
        }
    }
    require(b.p==b.end,"Trailing data in points3D.bin");
    offsets[count]=file.size();
    string error;
    #pragma omp parallel for num_threads(jobs) schedule(dynamic,1)
    for(int j=0;j<count;++j)try{
        auto& group=groups[j];
        auto& views=group.views;
        auto& output=group.observations;
        output.resize(n);
        Cursor r{file.data()+offsets[j],file.data()+offsets[j+1]};
        views.reserve((r.end-r.p)/16);
        while(r.p<r.end){
            r.p+=8;
            V pt{float(r.read<double>()),float(r.read<double>()),float(r.read<double>())};
            r.p+=3;
            float e=float(r.read<double>());
            if(!(std::isfinite(pt.norm2()) && std::isfinite(e) && e>=0))
                throw std::runtime_error("Invalid sparse point");
            uint64_t m=r.read<uint64_t>();
            if(views.size()+m>=UINT_MAX)throw std::runtime_error("Excessive track count");
            unsigned first=views.size();
            refit::Correction fit;
            for(uint64_t i=0;i<m;++i){
                unsigned id=r.read<unsigned>(),feature=r.read<unsigned>();
                if(id>=index.size()||index[id]<0)continue;
                int j=index[id];
                views.push_back(uint16_t(j));
                if(update){
                    auto target=s.prior_cams[j].project(pt);
                    if(!(target.z>1.e-6f))continue;
                    float w=1.f;
                    if(update==2){
                        const auto& p=*photo[j];
                        if(feature>=p.nobs)throw std::runtime_error("Point label outside image");
                        const auto* row=images->data()+p.data+24ull*feature;
                        double a,b;std::memcpy(&a,row,8);std::memcpy(&b,row+8,8);
                        float u=float(a*scale_x),v=float(b*scale_y);
                        float x=(u-target.x)/scale_x,y=(v-target.y)/scale_y;
                        float d=x*x+y*y;
                        if(!(d<36.f))continue;
                        w=1.f/(1.f+d/(o.cal_loss*o.cal_loss));
                        target.x=u;target.y=v;
                    }
                    fit.observe(s.cams[j],pt,target,s.films[j],s.w,s.h,o.film_weight,o.film_limit,w);
                }
            }
            unsigned end=views.size();
            if(end-first<2)continue;
            if(update)pt=pt+fit.delta(o.cal_pin);
            float quality=std::min(1.f,.2f*(end-first))/(1.f+.25f*e);
            for(unsigned i=first;i<end;++i){
                int a=views[i];
                V q=s.cams[a].project(pt);
                if(q.z<=(o.auto_scale?1.e-8f:o.zmin) || q.x<0 || q.y<0 || q.x>=s.w || q.y>=s.h)continue;
                if(o.ray_graph&&q.z>std::max(1.4f*o.zmax,2.f*o.hint))continue;
                output[a].push_back({{q.x,q.y,q.z,quality},first,end});
            }
        }
    }catch(const std::exception& exception){
        #pragma omp critical
        error=exception.what();
    }
    require(error.empty(),error);
    file.clear();
    size_t total_seeds=0;
    for(int i=0;i<n;++i){
        for(auto& group:groups)total_seeds+=group.observations[i].size();
        require(total_seeds<INT_MAX,"Too many training observations");
        s.offsets[i+1]=int(total_seeds);
    }
    s.seeds.reset(new Seed[total_seeds]);
    s.sources.resize(n*o.ncheck);
    s.median.resize(n);
    #pragma omp parallel for num_threads(jobs) schedule(dynamic,8)
    for(int i=0;i<n;++i){
        vector<float> z;
        vector<int> shared(n);
        int at=s.offsets[i];
        z.reserve(s.offsets[i+1]-at);
        for(auto& group:groups){
            for(auto& entry:group.observations[i]){
                z.push_back(entry.point.z);
                s.seeds[at++]=entry.point;
                for(unsigned p=entry.begin;p<entry.end;++p)++shared[group.views[p]];
            }
        }
        if(o.ray_graph){
            s.median[i]=ray_graph::depth(o.hint,quantile(z,.5f),int(z.size()),o.graph_depth);
            ray_graph::rank(s,o,i,shared,int(z.size()));
            continue;
        }
        s.median[i]=std::max(o.auto_scale?1.e-8f:.1f,quantile(z,.5f));
        vector<std::pair<float,int>> scores;
        scores.reserve(n);
        auto& c=s.cams[i];
        for(int j=0;j<n;++j)if(i!=j){
            auto& d=s.cams[j];
            float sine=(c.center-d.center).cross(c.rz).norm()/s.median[i];
            float small=std::min(1.f,sine/o.parallax);
            float large=std::min(1.f,.45f/std::max(sine,.01f));
            float front=std::clamp(1.1f*c.rz.dot(d.rz),.15f,1.f);
            scores.emplace_back(-(shared[j]+.01f)*((.2f+.8f*small)*large*front),j);
        }
        std::partial_sort(scores.begin(),scores.begin()+o.ncheck,scores.end());
        for(int j=0;j<o.ncheck;++j)s.sources[i*o.ncheck+j]=scores[j].second;
    }
}
