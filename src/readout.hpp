// Optional first-order line readout model. Camera order comes from the
// input image records. The signed coefficient describes the displacement
// at the top/bottom of the frame as a percentage of motion to the next
// photograph. Fast cuts and nearly stationary pairs get low leverage.
// Only enable this prior for approximately time-ordered image IDs.
inline void set_motion(Row& a,const vector<Camera>& cams,float fx,int flags){
    a.full=float(bool(flags&8));
    if(!(flags&(4|64)))return;
    int i=a.camera,lo=std::max(0,i-1),hi=std::min(i+1,int(cams.size())-1);
    if(hi<=lo)return;
    auto& c=cams[i];
    V point=c.center+c.unrotate({a.x,a.y,1.f})*(1.f/a.iz);
    V early=cams[lo].camera(point),late=cams[hi].camera(point);
    if(early.z*a.iz<.55f||late.z*a.iz<.55f)return;
    V flow=(late*(1.f/late.z)-early*(1.f/early.z))*(fx/(hi-lo));
    float rel=flow.norm2()/(128.f*128.f);
    float slope=.01f*a.h/(1.f+rel*rel);
    a.uline=slope*flow.x;a.vline=slope*flow.y;
}

// Project the optical correction once into the same polynomial supported
// by the RGB resampler. Sparse observations carry the depth-dependent part.
// A regular grid at the harmonic mean depth stabilizes empty image regions.
// Independent evaluation rows are excluded from both the solver and this fit.
struct FitField {
    System sys;
    Vec u,v;
    float iz=0,w=0;
    void add(const Row& r,const X& estimate,float weight,float ax,float bx){
        float x=(r.x-bx)/ax,y=r.h;
        Vec basis{{1,x,y,x*y,x*x-.25f,y*y-.25f,x*x*x,y*y*y,x*x*y,x*y*y}};
        float p,q,s,t;
        r.evaluate(estimate,p,q);r.central(estimate,s,t);
        for(int j=0;j<10;++j)for(int k=0;k<=j;++k)sys.v[j][k]+=weight*basis[j]*basis[k];
        u.add((p-s)*weight,basis);v.add((q-t)*weight,basis);
        iz+=r.iz*weight;w+=weight;
    }
};
inline void project_motion(Scene& s,const Fit& f,const Options& o,float fx,float sx,float sy,float ax,float ay,float bx,float by){
    // Fixed observation order within each camera, no shared accumulation.
    #pragma omp parallel for num_threads(f.jobs) schedule(dynamic,4)
    for(int i=0;i<s.n();++i){
        FitField field{};
        for(auto item:f.by_image[i]){
            const auto& r=f.data[item.first];
            field.add(r,f.sol,r.weight,ax,bx);
        }
        float iz=field.w>.01f?field.iz/field.w:1.f/std::max(.001f,o.hint);
        float weight=std::max(.1f,field.w*o.cal_field/49.f);
        for(int y=-3;y<=3;++y)for(int x=-3;x<=3;++x){
            Row p{};
            p.h=y/3.f;p.x=ax*x/3.f+bx;p.y=ay*p.h+by;
            p.iz=iz;p.camera=i;set_motion(p,s.cams,fx,o.cal_flags);
            field.add(p,f.sol,weight,ax,bx);
        }
        Vec reg{};for(int k=0;k<N;++k)reg[k]=.00001;
        field.sys.chol(reg);
        auto u=field.sys.solve(field.u),v=field.sys.solve(field.v);
        Film l{};
        for(int k=0;k<10;++k){l.x[k]=sx*u[k];l.y[k]=sy*v[k];}
        s.films[i]=l;
    }
}
