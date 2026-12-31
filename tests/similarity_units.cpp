#include "scene.cpp"
#include <random>
#include <cassert>
#include <cstdio>
using namespace tracks_lsq;
static V ortho(V p,int r){
    if(r==1)return {p.y,p.z,p.x};
    if(r==2)return {p.x*.8f+p.y*.6f,p.y*.8f-p.x*.6f,p.z};
    return p;
}
static vector<float> run(int mode,float scale,int rotation){
    std::mt19937 gen(3302);
    std::normal_distribution<float> sample;
    auto draw=[&](){return sample(gen);};
    Options o;
    o.cal_unit=3.75;o.cal_modes=mode;o.cal_pose=.002;
    o.cal_support=6;o.cal_couple=1;o.cal_pin=.000001;
    o.cal_rounds=2;o.cal_iterations=18;o.cal_frame=1;
    o.cal_flags=59;o.cal_local=5;o.cal_speed=.04;
    o.cal_square=.01;o.cal_lens=.03;o.cal_row=.26;o.cal_drift=.24;
    o.hint=1.65f*scale;
    Scene s;
    const int n=15;
    Fit f(n,2);
    for(int i=0;i<n;++i){
        Camera c{};
        c.rx=ortho({1,0,0},rotation);c.ry=ortho({0,1,0},rotation);c.rz=ortho({0,0,1},rotation);
        V origin=ortho({.5f*draw(),.5f*draw(),.1f*draw()},rotation);
        c.center=(origin+V{2.82f,-1.56f,3.22f}*float(rotation))*scale;
        s.cams.push_back(c);
    }
    s.radius=ray_graph::extent(s.cams).radius;
    for(int j=0;j<600;++j){
        Block t{};
        t.first=int(f.data.size());
        V p{.5f*draw(),.65f*draw(),2.f+.15f*draw()};
        p=(ortho(p,rotation)+V{2.82f,-1.56f,3.22f}*float(rotation))*scale;
        for(int k=0;k<8;++k){
            int i=(k+3*j)%n;
            const auto& c=s.cams[i];
            V q=c.rotate(p-c.center);
            float iz=1.f/q.z,x=q.x*iz,y=q.y*iz;
            float a=.08f*draw()+.3f*x*x-.04f*i*.5f,b=.07f*draw()-.17f*x*y+.01f*i;
            Row r{(c.rx-c.rz*x)*iz,(c.ry-c.rz*y)*iz,x,y,y*1.1f,iz,a,b,.86f,i};
            r.full=1;f.data.push_back(r);
        }
        t.last=int(f.data.size());f.tracks.push_back(t);
    }
    f.rig(o,s.cams,1760.,1759.99);
    f.solve_in_frame(o,s.cams,s.radius/o.cal_unit);
    gauge::fix(o,s,f);
    vector<float> pred;
    for(auto& a:f.data){
        float x,y;
        a.evaluate(f.sol,x,y);
        pred.push_back(x);pred.push_back(y);
    }
    return pred;
}
int main(){
    float worst=0;
    for(int mode:{2,8,15,16,17,18,19,20,21,22,23}){
        auto reference=run(mode,1,0);
        for(float scale:{.001f,64.f,1000.f})for(int r=0;r<3;++r){
            auto now=run(mode,scale,r);
            assert(now.size()==reference.size());
            double e=0;
            for(size_t j=0;j<now.size();++j){
                assert(std::isfinite(now[j])&&std::isfinite(reference[j]));
                if(scale==64&&r==0)assert(now[j]==reference[j]);
                double diff=now[j]-reference[j];
                e+=diff*diff;
            }
            float err=float(std::sqrt(e/now.size()));
            worst=std::max(worst,err);
            if(err>.001f)std::fprintf(stderr,"mode %d scale %g rotation %d rmse %g\n",mode,scale,r,err);
            assert(err<.001f);
        }
    }
    printf("Reprojection response under similarity change, maximum RMS %.6g px\n",worst);
}
