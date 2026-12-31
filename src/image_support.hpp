#pragma once
#include <cmath>
#include <algorithm>
// Amount of evidence available to constrain deviations of one camera.
// A cloud of correspondences confined to a tiny crop gives little
// information about the full sensor. Effective sample size is the total
// robust weight capped by a normalized centered second moment.
namespace image_support {
struct Footprint {
    double mass=0,sx=0,sy=0,q=0;
    void add(double x,double y,double w){
        mass+=w;sx+=x*w;sy+=y*w;q+=(x*x+y*y)*w;
    }
    double extent() const {
        if(mass<=0)return 0;
        double s=std::max(0.,q-(sx*sx+sy*sy)/mass);
        // normalized sensor spans [-1,1] in both directions, uniform
        // observations have mean squared radius 2/3
        return std::min(mass,1.5*s);
    }
    double multiplier(double support) const {
        double r=support/(.5+extent());
        return 1.+r*r;
    }
};
}
