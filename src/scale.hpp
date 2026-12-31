#pragma once
#include "device.cuh"

// Estimate the world-space size of one projected pixel from the median
// trusted depth of each training camera. Equal voting per camera prevents
// a close-up with numerous features from determining the whole scene scale.
// Run after tracks have been built. Neither RGB nor evaluation files enter.
inline void automatic_scale(const Scene& s,Options& o,Record& rec,int argc,char** argv){
    auto specified=[&](const char* flag){
        for(int i=1;i<argc;++i)if(string(argv[i])==flag)return true;
        return false;
    };
    auto percentile=[](vector<float>& v,float p){
        size_t i=size_t(p*(v.size()-1));
        std::nth_element(v.begin(),v.begin()+i,v.end());
        return v[i];
    };
    vector<float> footprints,distances;
    for(int i=0;i<s.n();++i){
        if(!o.pose_only && s.offsets[i+1]-s.offsets[i]<4)continue;
        auto c=s.cams[i];
        float m=s.median[i];
        if(!std::isfinite(m) || m<=0)continue;
        footprints.push_back(m/std::sqrt(c.fx*c.fy));
        distances.push_back(m);
    }
    require(!footprints.empty(),"Cannot estimate scale without training tracks or --pose-only --hint");
    float px=percentile(footprints,.5f),center=percentile(distances,.5f);
    float near=center*.09f,far=center*2.f;
    if(!o.pose_only){
        // A bounded number of sparse depths suffices to choose frustum
        // limits. Reject the extreme tails. This is a working volume for
        // observed structure, not an unbounded-scene or sky estimator.
        vector<float> samples;
        int n=s.offsets.back();
        for(long long i=0;i<n;i+=std::max(1,n/65536))samples.push_back(s.seeds[i].z);
        near=std::clamp(.35f*percentile(samples,.005f),center*.01f,center*.4f);
        far=std::clamp(1.14f*percentile(samples,.995f),center*1.35f,center*2.9f);
    }
    if(!specified("--zmin"))o.zmin=near;
    if(!specified("--zmax"))o.zmax=far;
    // The GauU presets express lengths at 0.0017 input units per pixel.
    // Explicit caller-supplied distances are already in the desired units.
    if(!specified("--length-unit"))o.length_unit=px/.0017f;
    float ratio=(px/.0017f)*o.pitch_factor;
    rec.metric("fit_range_unit",o.length_unit);
    if(!specified("--voxel"))o.voxel*=ratio;
    if(!specified("--pitch"))o.pitch*=ratio;
    if(!specified("--splat-trunc"))o.splat_trunc*=ratio;
    if(!specified("--trunc"))o.trunc*=ratio;
    require(std::isfinite(ratio+o.voxel+o.pitch+o.zmax+o.splat_trunc+o.trunc) && ratio>0.f &&
            o.zmax>o.zmin && o.zmin>0 && o.trunc>=o.voxel,"Invalid auto-scaled frustum or grid");
    rec.metric("median_pixel_size",px);rec.metric("median_scene_depth",center);
    rec.metric("length_scale",ratio);rec.metric("resolved_pitch",o.pitch);rec.metric("resolved_voxel",o.voxel);
    rec.metric("resolved_zmin",o.zmin);rec.metric("resolved_zmax",o.zmax);
    rec.metric("resolved_splat_trunc",o.splat_trunc);rec.metric("resolved_trunc",o.trunc);
}
