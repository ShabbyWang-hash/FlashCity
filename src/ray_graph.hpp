#pragma once
#include "pose.hpp"

// The RMS camera baseline is invariant to orientation and translation and
// scales linearly with the scene. The best common positive ray depth is
// the minimum of ||(C-Cbar)+z(D-Dbar)||^2. Its residual measures transverse
// extent. Use a finite lower bound on angular footprint for tight orbits.
namespace ray_graph {
struct Extent {
    float radius,ratio,depth;
    float size() const {return radius*std::max(.36f,ratio);}
};
inline Extent extent(const vector<Camera>& cams){
    double cp[3]{},cd[3]{};
    V origin=cams.front().center;
    for(auto& c:cams){
        auto p=c.center-origin;
        cp[0]+=p.x;cp[1]+=p.y;cp[2]+=p.z;
        cd[0]+=c.rz.x;cd[1]+=c.rz.y;cd[2]+=c.rz.z;
    }
    double m=cams.size();
    V p{float(cp[0]/m),float(cp[1]/m),float(cp[2]/m)};
    V d{float(cd[0]/m),float(cd[1]/m),float(cd[2]/m)};
    double pp=0,pd=0,dd=0;
    for(auto& c:cams){
        V a=c.center-origin-p,b=c.rz-d;
        pp+=a.norm2();pd+=a.dot(b);dd+=b.norm2();
    }
    require(pp>m*1.e-16&&std::isfinite(pp+dd+pd),"Need calibrated cameras with distinct centers");
    double z=std::max(0.,-pd/std::max(1.e-10,dd));
    return {float(std::sqrt(pp/m)),float(std::sqrt(std::clamp((pp+z*(2*pd+z*dd))/pp,0.,1.))),float(z)};
}
inline void scale(Scene& s,Options& o){
    auto e=extent(s.cams);
    s.radius=e.radius;s.dispersion=e.ratio;
    o.hint*=e.radius;
    o.zmin*=e.radius;
    // Allow support farther behind the object where lenses cover a
    // wider range of directions away from the same optical center.
    o.zmax*=e.radius+std::max(0.f,e.ratio-.40f)*e.radius*o.ray_expand;
    o.voxel*=e.size();o.pitch*=e.size();o.trunc*=e.size();
    o.splat_trunc*=e.size();o.length_unit*=e.size();
    require(o.zmin>0&&o.zmax>o.zmin&&o.hint>0&&std::isfinite(o.zmax+o.hint+o.pitch+o.voxel+o.length_unit),
            "Invalid camera scale");
}
inline float depth(float hint,float observed,int count,float blend){
    if(!count)return hint;
    float rho=blend*count/(count+80.f);
    return hint*std::exp(rho*std::log(std::clamp(observed/hint,.4f,2.f)));
}
// A ray-overlap prior and a covisibility likelihood share one ordering.
// The feature term vanishes for absent observations. They can still be
// useful as seeds, even when the ray prior is already very informative.
inline void rank(Scene& s,const Options& o,int i,const vector<int>& shared,int count){
    auto& c=s.cams[i];
    float z=s.median[i];
    float focus=std::clamp(1.f-1.5f*s.dispersion,.0f,1.f);
    float mass=o.graph_tracks*(1.f/(count+80.f));
    vector<std::pair<float,int>> scores;
    scores.reserve(s.n()-1);
    for(int j=0;j<s.n();++j)if(i!=j){
        auto& d=s.cams[j];
        V b=c.center-d.center;
        float range=b.norm2();
        float w=0;
        if(range>.0001f*z*z&&range<6.25f*z*z){
            float broad=candidate_weight(c,d,z,s.w,s.h,o.parallax);
            float tight=focus>0?focal_overlap(c,d,z,s.w,s.h,o.parallax):0.f;
            float sine=b.cross(c.rz).norm()/z;
            float near=std::min(1.f,sine/o.parallax);
            float far=std::min(1.f,.45f/std::max(sine,.01f));
            float front=std::clamp(1.1f*c.rz.dot(d.rz),.15f,1.f);
            float obs=mass*shared[j]*(.2f+.8f*near)*far*front;
            w=broad+focus*(tight-broad)+obs;
        }
        scores.emplace_back(-w,j);
    }
    std::partial_sort(scores.begin(),scores.begin()+o.ncheck,scores.end());
    for(int j=0;j<o.ncheck;++j)s.sources[i*o.ncheck+j]=scores[j].second;
}
inline void no_tracks(Scene& s,const Options& o){
    s.sources.resize(size_t(s.n())*o.ncheck);
    s.median.assign(s.n(),o.hint);
    const vector<int> empty(s.n(),0);
    #pragma omp parallel for num_threads(o.threads) schedule(dynamic,8)
    for(int i=0;i<s.n();++i)rank(s,o,i,empty,0);
}
}
