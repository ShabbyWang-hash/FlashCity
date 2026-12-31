#pragma once
// Included in tracks_lsq. A common infinitesimal similarity changes no
// first-order camera observations. Keep the output in the input frame by
// removing the part of the estimated motion explained by this gauge.
// All perturbations here are scaled by the same focal length.
namespace gauge {
struct Motion {
    V shift{},spin{};
    float scale=0;
    V operator()(V p)const{return shift+spin.cross(p)+p*scale;}
};
struct Anchor {
    V position,change;
    float weight;
};
inline Motion estimate(const vector<Anchor>& anchors,float clip){
    Motion m;
    // Fit a single seven-parameter frame change. Normalization by a common
    // unit and centering in the caller keep this tiny system well scaled.
    for(int iteration=0;iteration<(clip>0?3:1);++iteration){
        System sys;
        Vec b{};
        for(auto a:anchors){
            auto [x,y,z]=a.position;
            auto d=a.change;
            float w=a.weight;
            if(iteration){
                float r2=(d-m(a.position)).norm2();
                w/=std::sqrt(1.f+r2/(clip*clip));
            }
            double v[3][7]={{1,0,0,0,z,-y,x},{0,1,0,-z,0,x,y},{0,0,1,y,-x,0,z}};
            for(int i=0;i<7;++i){
                b[i]+=w*(v[0][i]*d.x+v[1][i]*d.y+v[2][i]*d.z);
                for(int j=0;j<=i;++j)
                    sys.v[i][j]+=w*(v[0][i]*v[0][j]+v[1][i]*v[1][j]+v[2][i]*v[2][j]);
            }
        }
        Vec ridge{};
        for(int k=0;k<N;++k)ridge[k]=std::max(1.e-8,1.e-7*sys.v[0][0]);
        sys.chol(ridge);
        Vec a=sys.solve(b);
        m={{float(a[0]),float(a[1]),float(a[2])},{float(a[3]),float(a[4]),float(a[5])},float(a[6])};
    }
    return m;
}
inline void remove(Vec& camera,const Camera& c,V center,Motion m,float strength){
    V r=c.rotate(m.spin)*strength;
    V v=c.rotate(m(c.center-center))*strength;
    camera[0]+=r.y;camera[1]-=r.x;camera[2]+=r.z;
    camera[3]+=v.x;camera[4]+=v.y;camera[5]+=v.z;
}
inline Motion solve(const Options& o,const Scene& s,const Fit& f,V origin,float unit){
    vector<Anchor> anchors;
    anchors.reserve(f.tracks.size()+s.n());
    const float inv=1.f/unit;
    double mass=0;
    for(auto& t:f.tracks)if(!t.test){
        auto& a=f.data[t.first];
        const auto& c=s.cams[a.camera];
        V p=(c.center-origin+c.unrotate({a.x,a.y,1})*(1.f/a.iz))*inv;
        if(p.norm2()>64)continue;
        V rhs{};
        for(int i=t.first;i<t.last;++i){
            const auto& r=f.data[i];
            float u,v;r.evaluate(f.sol,u,v);
            rhs=rhs-(r.a*u+r.b*v)*r.weight;
        }
        V change=t.apply(rhs)*inv;
        // Falling weight for poorly triangulated and distant anchors.
        float uncertainty=(t.a.x+t.b.y+t.c.z)*inv*inv;
        float w=1.f/(1.f+std::max(0.f,uncertainty)*o.cal_uncertainty);
        if(!std::isfinite(w+change.norm2()))continue;
        anchors.push_back({p,change,w});
        mass+=w;
    }
    if(o.cal_center>0){
        float prior=float(std::max(mass,1.)/s.n())*o.cal_center;
        for(int i=0;i<s.n();++i){
            auto& d=f.sol[i];
            V t{float(d[3]),float(d[4]),float(d[5])};
            auto& c=s.cams[i];
            anchors.push_back({(c.center-origin)*inv,c.unrotate(t)*(-inv),prior});
        }
    }
    auto m=estimate(anchors,o.cal_clip);
    m.shift=m.shift*unit;
    return m;
}
inline void fix(const Options& o,const Scene& s,Fit& f){
    V center{};
    for(auto& c:s.cams)center=center+(c.center-s.cams[0].center);
    center=s.cams[0].center+center*(1.f/s.n());
    float unit=std::max(s.radius,std::max(o.hint,o.cal_unit?0.f:.01f));
    Motion m=solve(o,s,f,center,unit);
    if(o.inspect)std::printf("frame_delta %.7g %.7g %.7g %.7g %.7g %.7g %.7g\n",
        m.shift.x,m.shift.y,m.shift.z,m.spin.x,m.spin.y,m.spin.z,m.scale);
    for(int i=0;i<s.n();++i)remove(f.sol[i],s.cams[i],center,m,o.cal_frame);
}
}
