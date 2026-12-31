// CPU-only checks for the matrix-free calibration solver.
// Include the same internal camera implementation used by the executable.
#include "scene.cpp"
#include <random>
using namespace tracks_lsq;
int main(){
    std::mt19937 gen(20261230);
    std::uniform_real_distribution<float> dist(-.95f,.95f);
    auto rand=[&](){return dist(gen);};
    double jac=0,dual=0,shutter=0;
    for(int i=0;i<4000;++i){
        Row r{};r.iz=1.5f+rand();
        r.x=rand();r.y=rand();r.h=rand();r.full=float(i%2);
        r.uline=rand();r.vline=rand();
        X a(2),b(2);
        for(auto& v:a)for(int j=0;j<N;++j)v[j]=rand();
        Vec u,v,x,y;r.jacobian(u,v,x,y);
        double s=u.dot(a[0])+x.dot(a[1]),t=v.dot(a[0])+y.dot(a[1]);
        float p,q;r.evaluate(a,p,q);
        jac=std::max(jac,std::hypot(s-p,t-q));
        double a1=rand(),a2=rand();
        r.transpose(a1,a2,b);
        dual=std::max(dual,std::abs(s*a1+t*a2-Fit::dot(a,b)));
    }
    if(jac>=4.e-6||dual>=4.e-6)throw std::runtime_error("Jacobian inconsistency");

    // The line timing is common, the points and the frame poses differ.
    // Hold poses tightly here to isolate velocity normalization and sign.
    constexpr int n=16;
    Fit ls(n,4);
    vector<Camera> cams(n);
    for(int i=0;i<n;++i){
        auto& c=cams[i];
        c.center={.014f*i,.03f*std::sin(i*.42f),.006f*std::cos(i*.73f)};
        c.rx={1,0,0};c.ry={0,1,0};c.rz={0,0,1};c.t=c.center*(-1.f);
    }
    constexpr float k=.87f;
    for(int j=0;j<1200;++j){
        Block t{};t.first=ls.data.size();
        V p{.6f*rand(),.42f*rand(),1.85f+rand()*.62f};
        for(int v=0;v<n;++v){
            Camera c=cams[v];V p0=c.camera(p);
            float iz=1/p0.z;
            Row r{};r.camera=v;r.x=p0.x*iz;r.y=p0.y*iz;r.h=r.y*2.f;r.iz=iz;
            r.a=(c.rx-c.rz*r.x)*iz;r.b=(c.ry-c.rz*r.y)*iz;r.weight=1;
            set_motion(r,cams,1450.f,4);
            // Known positive readout shift from camera motion.
            r.rx=k*r.uline;r.ry=k*r.vline;
            ls.data.push_back(r);
        }
        t.last=ls.data.size();ls.tracks.push_back(t);
    }
    Options o;o.cal_pose=8.e5f;o.cal_flags=4;o.cal_speed=.00013f;
    o.cal_iterations=40;o.cal_pin=.00003f;ls.solve(o);
    shutter=ls.sol.back()[5];
    std::printf("Jacobian max %.10g\nAdjoint max %.10g\nLine time expected %.6g recovered %.8g\n",jac,dual,k,shutter);
    if(std::abs(shutter-k)>.001)throw std::runtime_error("Incorrect simulated readout");
}
