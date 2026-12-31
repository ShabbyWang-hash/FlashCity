// Scale the surfel lattice by the physical spread of overlapping optical
// axes. For positive depth z, E |C + zD - mean(C + zD)|^2 is quadratic.
// Its minimizer cancels the first-order variation from orbiting the
// subject, leaving transverse scene extent and framing variability.
namespace extent {
inline void resolve(const Scene& s,Options& o,Record& rec){
    V p{},d{};
    for(auto& c:s.cams){p=p+c.center;d=d+c.rz;}
    p=p*(1.f/s.n());d=d*(1.f/s.n());
    double pp=0,pd=0,dd=0;
    for(auto& c:s.cams){
        V dp=c.center-p,dr=c.rz-d;
        pp+=dp.norm2();pd+=dp.dot(dr);dd+=dr.norm2();
    }
    double z=std::max(0.,-pd/std::max(1.e-8,dd));
    double spread=std::sqrt(std::max(0.,(pp+z*(2*pd+z*dd))/s.n()));
    double radius=std::sqrt(pp/s.n());
    require(std::isfinite(spread+radius)&&radius>1.e-5,"No camera baseline");
    // The same number of images can cover a small orbit or several
    // directions in a room. Budget fine matches according to measured
    // framing dispersion. The first, all-view sweep stays unchanged.
    if(o.axis_reserve || o.axis_relax || o.axis_density){
        float q=std::clamp((float(spread/radius)-o.axis_onset)/(o.axis_full-o.axis_onset),0.f,1.f);
        q=q*q*(3.f-2.f*q);
        int reserve=std::lround(q*o.axis_reserve);
        o.refine_views+=reserve;
        rec.metric("axis_fraction",q);rec.metric("axis_add",reserve);
        float a=o.axis_relax*q;
        o.front*=1.f-.46f*a;
        o.trim*=1.f-.15f*a;
        o.vis_support*=1.f-.30f*a;
        o.birth_mass*=1.f-.21f*a;
        o.field_min*=1.f-.15f*a;
        o.confidence*=1.f-.15f*a;
        rec.metric("axis_field",o.field_min);rec.metric("axis_trim",o.trim);
        float size=1.f+o.axis_density*q*.24f;
        o.voxel*=size;o.pitch*=size;o.trunc*=size;o.splat_trunc*=size;
    }
    float factor=std::clamp(float(spread/(o.ray_spread*radius)),o.ray_min,o.ray_max);
    float f=std::pow(factor,o.ray_power);
    rec.metric("axis_range",z);rec.metric("axis_spread",spread);rec.metric("orbit_radius",radius);
    rec.metric("axis_ratio",factor);
    o.voxel*=f;o.pitch*=f;o.trunc*=f;o.splat_trunc*=f;
    // A large field of view needs room behind the average subject. Do
    // not shorten the common near-far interval for convergent orbits.
    float expand=std::max(0.f,factor-1);
    o.zmax+=o.ray_far*expand*float(radius);
    o.length_unit*=std::pow(factor,o.ray_gain);
    o.tolerance*=1.f+o.ray_tol*expand;
    o.subpixel_window*=1.f+o.ray_window*expand;
    rec.metric("axis_pitch",o.pitch);rec.metric("axis_far",o.zmax);
    rec.metric("axis_length_unit",o.length_unit);
}
}
