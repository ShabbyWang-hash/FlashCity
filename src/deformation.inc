    // Project global infinitesimal point motions into camera space by
    // minimizing the reprojection of each trial motion against the same
    // observations and nuisance priors used by the solver. Simultaneous
    // lens adjustment permits the low-eigenvalue directions to mix optics
    // and pose. No assumed vertical, camera order or surface category.
    const vector<Camera>* geometry=nullptr;
    vector<X> coarse_modes(const Options& o){
        const auto& cams=*geometry;
        V origin{};
        for(auto& c:cams)origin=origin+(c.center-cams.front().center);
        origin=cams.front().center+origin*(1.f/cameras);
        double energy=0;
        for(auto& c:cams)energy+=(c.center-origin).norm2();
        const float unit=float(std::sqrt(energy/cameras));
        if(unit<1.e-7f)return {};
        // Options 1..3 use affine, radial quadratic or complete quadratic
        // monomials. The fourth option isolates shared sensor responses.
        int order=o.cal_modes&3;
        bool quotient=o.cal_modes>=8;
        bool lens=!quotient&&(o.cal_modes&4);
        const int size=order==0?0:order==1?4:order==2?5:10;
        const int cols=quotient?projective::count(o.cal_modes):size*3;
        vector<X> projected(cols,X(cameras+1)),shared(cols,X(cameras));
        if(cols){
            #pragma omp parallel for num_threads(jobs) schedule(dynamic,4)
            for(int j=0;j<cameras;++j){
                auto& c=cams[j];
                for(auto item:by_image[j]){
                    auto& a=data[item.first];
                    V p=(c.center-origin+c.unrotate({a.x,a.y,1})*(1.f/a.iz))*(1.f/unit);
                    if(quotient){
                        V field[18];
                        projective::fields(p,o.cal_modes,field);
                        Vec u,v,g,h;a.jacobian(u,v,g,h);
                        double t=unit*a.weight*item.second;
                        for(int k=0;k<cols;++k){
                            double x=t*field[k].dot(a.a),y=t*field[k].dot(a.b);
                            auto& local=projected[k][j];
                            auto& global=shared[k][j];
                            for(int l=0;l<N;++l)local[l]+=u[l]*x+v[l]*y;
                            for(int l=0;l<9;++l)global[l]+=g[l]*x+h[l]*y;
                        }
                        continue;
                    }
                    // A smooth normalization limits the leverage of
                    // distant feature tracks in the quadratic terms.
                    float x=p.x,y=p.y,z=p.z;
                    float b=1.f/std::sqrt(1.f+.35f*p.norm2());
                    float phi[10]={1,x,y,z,(order==2?p.norm2():x*x)*b,y*y*b,z*z*b,x*y*b,x*z*b,y*z*b};
                    double ax[3]={a.a.x,a.a.y,a.a.z},ay[3]={a.b.x,a.b.y,a.b.z};
                    Vec u,v,g,h;a.jacobian(u,v,g,h);
                    for(int r=0;r<3;++r){
                        Vec local{},global{};
                        double t=unit*a.weight*item.second;
                        local.add(t*ax[r],u);local.add(t*ay[r],v);
                        global.add(t*ax[r],g);global.add(t*ay[r],h);
                        for(int k=0;k<size;++k){
                            projected[3*k+r][j].add(phi[k],local);
                            shared[3*k+r][j].add(phi[k],global);
                        }
                    }
                }
            }
        }
        for(int k=0;k<cols;++k)for(auto& p:shared[k])projected[k].back().add(1.,p);
        if(lens)for(int i=0;i<9;++i){
            X g(cameras+1);g.back()[i]=1.;
            projected.push_back(std::move(g));
        }
        X tmp(cameras+1);
        for(auto& mode:projected){
            precondition(pre,cross,mode,tmp);
            mode.swap(tmp);
        }
        return projected;
    }
