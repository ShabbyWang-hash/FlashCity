#include "ray_graph.hpp"
#include <cassert>
#include <cmath>
static vector<Camera> rig(float distance,float scale,V origin,bool parallel){
    vector<Camera> v;
    for(int i=0;i<24;++i){
        float a=float(M_PI*i/12.);
        V d{std::cos(a),std::sin(a),0};
        V z=parallel?V{0,0,1}:d*(-1.f);
        V x{-d.y,d.x,0},y=z.cross(x),p=origin+d*(distance*scale);
        Camera k{x,y,z,{},p,860,860,800,560};
        k.t=k.rotate(p)*(-1.f);
        v.push_back(k);
    }
    return v;
}
static bool close(float x,float y,float t=1.e-5f){return std::abs(x-y)<t;}
int main(){
    for(float scale:{.01f,.5f,1.f,27.f,1000.f}){
        for(bool parallel:{false,true}){
            Scene s;
            s.cams=rig(1.45f,scale,{7.f,-3.f,11.f},parallel);
            s.w=1600;s.h=1120;
            auto e=ray_graph::extent(s.cams);
            assert(close(e.radius/scale,1.45f,4.e-5f));
            assert(close(e.ratio,parallel?1.f:0.f,.001f));
            Options o;o.hint=.9f;o.threads=2;o.zmin=.2f;o.zmax=3;
            o.pitch=.002f;
            ray_graph::scale(s,o);
            assert(close(o.hint/scale,1.45f*.9f,.0001f));
            assert(close(o.pitch/scale,.002f*1.45f*(parallel?1.f:.36f)));
            ray_graph::no_tracks(s,o);
            assert(s.sources.size()==s.n()*o.ncheck);
            for(int i=0;i<s.n();++i){
                auto a=s.sources.begin()+i*o.ncheck;
                vector<int> v(a,a+o.ncheck);
                std::sort(v.begin(),v.end());
                assert(std::adjacent_find(v.begin(),v.end())==v.end());
                assert(std::find(v.begin(),v.end(),i)==v.end());
            }
        }
    }
    vector<Camera> fixed(6);
    bool failed=false;
    try{ray_graph::extent(fixed);}catch(...){failed=true;}
    assert(failed);
    assert(ray_graph::depth(4.f,0.f,0,.9f)==4.f);
    assert(close(ray_graph::depth(4.f,5.f,80,1.f),std::sqrt(20.f)));
    for(float r:{1.e-3f,1.f,100.f,1000000.f}){
        float z=ray_graph::depth(2.f,r,400,1);
        assert(z>0.8&&z<4.);
    }
}
