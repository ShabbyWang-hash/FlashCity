#pragma once
#include "core.hpp"

// Local planes are latent nuisance variables in the camera least squares.
// For each group, eliminate the individual points and then the three plane
// parameters. In the reduced camera system this contributes a positive
// semidefinite penalty on the part of normal motion that cannot be explained
// by a tilt or translation of the whole plane.
namespace plane_ties {
struct Mat {
    V x{},y{},z{};
    void add(V a,float w){x=x+a*(w*a.x);y=y+a*(w*a.y);z=z+a*(w*a.z);}
    void pin(float r){x.x+=r;y.y+=r;z.z+=r;}
    V apply(V a)const{return {x.dot(a),y.dot(a),z.dot(a)};}
    Mat adj()const{return {y.cross(z),z.cross(x),x.cross(y)};}
    Mat inverse()const{
        auto q=adj();
        float inv=1.f/std::max(1.e-30f,x.dot(q.x));
        return {q.x*inv,q.y*inv,q.z*inv};
    }
    float trace()const{return x.x+y.y+z.z;}
};
struct Sample {V p;int track;float w;};
struct Link {int track;V phi;float target,base; V lift{};float weight=0.f;};
struct Group {
    V n;
    vector<Link> links;
    Mat inv{};
    template<class Block>
    void factor(const vector<Block>& blocks){
        Mat gram{};
        for(auto& a:links){
            a.lift=blocks[a.track].apply(n);
            a.weight=a.base/(1.f+a.base*std::max(0.f,n.dot(a.lift)));
            gram.add(a.phi,a.weight);
        }
        gram.pin(std::max(1.e-15f,1.e-7f*gram.trace()));
        inv=gram.inverse();
    }
    V plane(const vector<V>& displacements,bool rhs)const{
        V p{};
        for(auto& a:links){
            float z=displacements[a.track].dot(n)+(rhs?a.target:0.f);
            p=p+a.phi*(a.weight*z);
        }
        return inv.apply(p);
    }
};
inline float sq(float x){return x*x;}
struct Finder {
    vector<Group> groups;
    float fx,sigma,minimum,relax,stiff;
    int limit,depth;
    unsigned seed=2298791;
    unsigned next(unsigned count){
        seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
        return unsigned((uint64_t(seed)*count)>>32);
    }
    bool detect(vector<Sample>& cloud){
        int n=int(cloud.size()),cap=std::min(3000,n);
        if(n<50)return false;
        float high=0;
        V normal{},origin{};
        int iters=std::min(896,std::max(48,n/13));
        float inv=1.f/sigma;
        for(int trial=0;trial<iters;++trial){
            V p=cloud[next(n)].p;
            V d=cloud[next(n)].p-p,e=cloud[next(n)].p-p;
            V g=d.cross(e);
            if(g.norm2()<.015f*sq(sq(minimum)))continue;
            V a=g.unit()*inv;
            float score=0;
            for(int j=0;j<cap;++j){
                const auto& obs=cloud[j];
                float r=(obs.p-p).dot(a);
                if(fabsf(r)<2.f)score+=obs.w*sq(1.f-.25f*r*r);
            }
            if(score>high){high=score;normal=g.unit();origin=p;}
        }
        if(high<13.f)return false;
        float wide=0,mass=0;
        for(int pass=0;pass<6;++pass){
            V offset{};Mat k{};
            mass=0;
            float narrow=inv/std::max(1.f,2.6f-pass*.45f);
            for(auto& a:cloud){
                V d=a.p-origin;
                float e=narrow*d.dot(normal);
                if(fabsf(e)>4.f)continue;
                float w=a.w/sq(1.f+.72f*e*e);
                mass+=w;offset=offset+d*w;k.add(d,w);
            }
            if(mass<12)return false;
            V dc=offset*(1.f/mass);
            origin=origin+dc;
            k.add(dc,-mass);
            float trace=k.trace();
            k.pin(1.e-6f*trace);
            Mat cof=k.adj();
            for(int it=0;it<3;++it)normal=cof.apply(normal).unit();
            if(normal.norm2()<.99f||!(trace>0))return false;
            wide=normal.dot(cof.apply(normal))/(std::max(1.e-24f,trace*mass));
        }
        if(!(wide>minimum*minimum))return false;
        Group group{normal,{}};
        V a=normal.cross(std::abs(normal.x)<.8f?V{1,0,0}:V{0,1,0}).unit();
        V b=normal.cross(a);
        float w0=stiff/sq(fx*sigma),rho=1.f/std::sqrt(wide);
        float inner=0,outer=0;
        for(auto& sample:cloud){
            V d=sample.p-origin;
            float z=d.dot(normal),err=std::abs(z)*inv;
            if(err>=2.f){if(err<4.f)outer+=sample.w;continue;}
            float w=sample.w*sq(1.f-.25f*err*err);
            inner+=w;
            V phi{1.f,d.dot(a)*rho,d.dot(b)*rho};
            group.links.push_back({sample.track,phi,z*fx*relax,w0*w});
        }
        if(group.links.size()<28 || inner<.95f*outer || inner<18.f)return false;
        groups.push_back(std::move(group));
        auto tail=std::remove_if(cloud.begin(),cloud.end(),[&](Sample s){
            return std::abs((s.p-origin).dot(normal))<2.f*sigma;
        });
        cloud.erase(tail,cloud.end());
        return true;
    }
    void partition(vector<Sample> cloud,int level){
        int tries=level==depth?limit:std::min(3,limit);
        for(int i=0;i<tries&&int(groups.size())<limit;++i)if(!detect(cloud))break;
        if(level>=depth||int(groups.size())>=limit||cloud.size()<145)return;
        V mean{},spread{};
        for(auto& s:cloud)mean=mean+s.p;
        mean=mean*(1.f/float(cloud.size()));
        for(auto& s:cloud){
            V d=s.p-mean;spread=spread+V{d.x*d.x,d.y*d.y,d.z*d.z};
        }
        V axis=spread.x>spread.y&&spread.x>spread.z?V{1,0,0}:
            spread.y>spread.z?V{0,1,0}:V{0,0,1};
        vector<Sample> a,b;
        for(auto t:cloud)((t.p-mean).dot(axis)>0?a:b).push_back(t);
        if(a.empty()||b.empty())return;
        partition(std::move(a),level+1);partition(std::move(b),level+1);
    }
    vector<Group> solve(vector<Sample> pts){
        // Fixed permutation makes the coarse scoring subset spatially mixed.
        for(int j=int(pts.size());j>1;--j)std::swap(pts[j-1],pts[next(j)]);
        partition(std::move(pts),0);
        return std::move(groups);
    }
};
}
