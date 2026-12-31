    // Express the translation columns of every camera Jacobian and the
    // eliminated point coordinates in the same units. If X' = X / L,
    // then J' = J L and (J'^T J')^-1 = (J^T J)^-1 / L². The pose prior,
    // damping floor, Schur complement and PCG stopping rule now see the
    // same problem when an input model changes from metres to millimetres.
    // Only the physical quantities are converted back at the boundary.
    void solve_in_frame(const Options& o,const vector<Camera>& cams,float length){
        geometry=&cams;
        if(!o.cal_unit){solve(o);return;}
        require(std::isfinite(length)&&length>0,"Invalid bundle length");
        vector<Camera> normalized(cams);
        V origin=cams.front().center;
        float inv=1.f/length;
        for(auto& c:normalized)c.center=(c.center-origin)*inv;
        geometry=&normalized;
        // Exact membership for the diagnostic fold, including its digest.
        vector<Row> saved;
        if(o.hold_ties)saved=data;
        auto rescale=[&](float scale){
            #pragma omp parallel for num_threads(jobs) schedule(static)
            for(size_t i=0;i<data.size();++i){
                auto& r=data[i];
                r.a=r.a*scale;r.b=r.b*scale;r.iz*=scale;
            }
        };
        rescale(length);
        solve(o);
        geometry=&cams;
        for(int i=0;i<cameras;++i){
            for(int j:{3,4,5,10,11,12})sol[i][j]*=length;
        }
        float area=length*length;
        for(auto& t:tracks){
            t.a=t.a*area;t.b=t.b*area;t.c=t.c*area;
        }
        precise.clear();
        if(!o.hold_ties)rescale(inv);
        else for(size_t i=0;i<data.size();++i){
            auto& r=data[i];
            r.a=saved[i].a;r.b=saved[i].b;r.iz=saved[i].iz;
        }
    }
