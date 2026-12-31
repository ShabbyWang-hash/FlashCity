#pragma once
#include "core.hpp"
// Detect large, measured planes without assuming an upright scene or a
// prescribed number of walls. Positions are expressed in lattice units.
// The fixed sample ordering makes the CPU fit independent of worker count.
namespace layout {
constexpr int maximum=24;
struct Witness {V p;float weight;V n;float pad;};
struct Patch {
    V n;float d;
    V a;float left;
    V b;float top;
    int cols,rows,first;
    float step;
};
struct Peak {V n;float d;double score;float spread;};
struct Estimate {
    vector<Patch> patches;
    int cells=0;
    double total=0;
};
inline V tangent(V n){
    V e=std::abs(n.x)<.75f?V{1,0,0}:V{0,1,0};
    return n.cross(e).unit();
}
inline double sq(double x){return x*x;}
inline vector<V> axes(const vector<Witness>& pts,double total){
    constexpr int sides=11,nb=sides*sides*sides;
    vector<float> bins(nb,0.f);
    auto at=[](float f){return std::clamp(int(std::floor(5.f*f+5.5f)),0,10);};
    for(auto& p:pts){
        V n=p.n;
        float v=std::abs(n.x)>std::abs(n.y)?n.x:n.y;
        if(std::abs(n.z)>std::abs(v))v=n.z;
        if(v<0)n=n*(-1.f);
        bins[(at(n.x)*sides+at(n.y))*sides+at(n.z)]+=p.weight;
    }
    vector<int> ids(nb);std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){return bins[i]>bins[j];});
    vector<V> result;
    auto known=[&](V n,float threshold){
        for(V k:result)if(std::abs(k.dot(n))>threshold)return true;
        return false;
    };
    for(int i=0;i<44&&result.size()<5;++i){
        int j=ids[i];
        if(bins[j]<total*.00035)break;
        V n{float(j/(sides*sides)-5),float((j/sides)%sides-5),float(j%sides-5)};
        n=n.unit();if(known(n,.922f))continue;
        double mass=0;
        for(float radius:{.39f,.28f,.20f,.15f}){
            V sum{};mass=0;
            float k=1.f/(radius*radius);
            for(auto& v:pts){
                float d=v.n.dot(n);
                float q=1.f-k*(1.f-d*d);
                if(q<=0)continue;
                float w=v.weight*q*q;
                sum=sum+v.n*std::copysign(w,d);
                mass+=w;
            }
            n=sum.unit();
            if(mass<.006*total)break;
        }
        if(mass>=.009*total&&!known(n,.91f))result.push_back(n);
    }
    return result;
}
struct Pick {int i;float w,z;};
// Solve a local height regression with robust reweighting, independently
// for each normal/offset peak. The lesser tangent variance rejects rails.
inline Peak refine(const vector<Witness>& pts,const vector<Pick>& samples,V axis,float seed,float width){
    V n=axis;
    float d=seed;
    double weight=0,spread=0,sign=0;
    for(double radius:{6.,3.5,2.4,1.8,1.35}){
        V u=tangent(n),v=n.cross(u);
        double a=0,b=0,c=0,aa=0,ab=0,bb=0,ac=0,bc=0;
        weight=sign=0;
        for(auto pick:samples){
            if(std::abs(pick.z-seed)>16.f*width)continue;
            auto& t=pts[pick.i];
            double x=u.dot(t.p),y=v.dot(t.p),z=n.dot(t.p)-d;
            double w=pick.w/sq(1.+sq(z/(radius*width)));
            a+=x*w;b+=y*w;c+=z*w;weight+=w;
            aa+=w*x*x;bb+=w*y*y;ab+=w*x*y;ac+=w*x*z;bc+=w*y*z;
            sign+=w*n.dot(t.n);
        }
        if(weight<1.e-7)return {};
        a/=weight;b/=weight;c/=weight;
        aa=aa/weight-a*a;bb=bb/weight-b*b;ab=ab/weight-a*b;
        ac=ac/weight-a*c;bc=bc/weight-b*c;
        double det=aa*bb-ab*ab;
        if(det<=0)return {};
        spread=det/std::max(1.e-6,aa+bb);
        double du=(ac*bb-ab*bc)/det,dv=(bc*aa-ab*ac)/det;
        V m=n-u*float(du)-v*float(dv);
        d=float((d+c-du*a-dv*b)/m.norm());n=m.unit();
        if(n.dot(axis)<.98f)return {};
    }
    if(sign<0){n=n*(-1.f);d=-d;}
    return {n,d,weight,float(std::sqrt(spread))};
}
inline vector<Peak> offsets(const vector<Witness>& pts,V axis,double total,const MomentOptions& o){
    float width=o.panel_sigma;
    vector<Pick> votes;
    int start=0,end=0;
    for(int i=0;i<int(pts.size());++i){
        auto& p=pts[i];float v=p.n.dot(axis);
        float a=(v*v-.66f)*(1.f/.34f);
        if(a<=0.f)continue;
        float z=p.p.dot(axis);
        int c=int(std::round(z/width));
        start=std::min(c,start);end=std::max(c,end);
        votes.push_back({i,p.weight*a*a,z});
    }
    if(end-start>2000000)return {};
    int length=end-start+21;
    vector<double> hist(length),smooth(length);
    for(auto q:votes)hist[int(std::round(q.z/width))-start+10]+=q.w;
    vector<std::pair<double,int>> candidates;
    for(int i=4;i<length-4;++i)for(int j=-4;j<=4;++j)smooth[i]+=hist[i+j]*std::exp(-.165*sq(j));
    for(int i=5;i<length-5;++i){
        if(smooth[i]<o.panel_min*total*.55)continue;
        bool peak=true;
        for(int k=1;k<=5;++k)if(smooth[i-k]>=smooth[i]||smooth[i+k]>smooth[i])peak=false;
        if(peak)candidates.emplace_back(smooth[i],i);
    }
    std::sort(candidates.rbegin(),candidates.rend());
    vector<Peak> answer;
    for(int j=0;j<std::min(12,int(candidates.size()));++j){
        float d=float(candidates[j].second+start-10)*width;
        Peak p=refine(pts,votes,axis,d,width);
        if(p.score<o.panel_min*total||p.spread<o.panel_extent)continue;
        bool close=false;
        for(auto& e:answer)if(std::abs(p.d-std::copysign(1.f,p.n.dot(e.n))*e.d)<4.f*width&&
                                   std::abs(e.n.dot(p.n))>.99996f)close=true;
        if(!close)answer.push_back(p);
    }
    return answer;
}
inline Estimate find(const vector<Witness>& sample,const MomentOptions& o){
    Estimate result;
    vector<Witness> pts;pts.reserve(sample.size());
    double total=0;
    for(auto t:sample)if(t.weight>0.f&&t.n.norm2()>.9f&&std::isfinite(t.p.norm2())){
        pts.push_back(t);total+=t.weight;
    }
    if(pts.size()<256)return result;
    auto directions=axes(pts,total);
    vector<vector<Peak>> peaks(directions.size());
    int jobs=std::max(1,int(directions.size()));
    #pragma omp parallel for schedule(static) num_threads(jobs)
    for(int j=0;j<int(directions.size());++j)peaks[j]=offsets(pts,directions[j],total,o);
    vector<Peak> all;
    for(auto& group:peaks)all.insert(all.end(),group.begin(),group.end());
    std::stable_sort(all.begin(),all.end(),[](Peak a,Peak b){return a.score>b.score;});
    for(auto peak:all){
        V n=peak.n,a=tangent(n),b=n.cross(a);
        float low=1.e20f,high=-low,left=low,right=-low;
        for(auto& v:pts){
            if(v.n.dot(n)<.62f||std::abs(v.p.dot(n)-peak.d)>3.5f*o.panel_sigma)continue;
            float x=a.dot(v.p),y=b.dot(v.p);
            left=std::min(left,x);right=std::max(right,x);
            low=std::min(low,y);high=std::max(high,y);
        }
        if(!(right>left&&high>low))continue;
        float step=std::max(o.panel_cell,std::max(right-left,high-low)/796.f);
        left=std::floor(left/step)-3.f;low=std::floor(low/step)-3.f;
        int cols=4+int(std::ceil(right/step)-left),rows=4+int(std::ceil(high/step)-low);
        result.patches.push_back(Patch{n,peak.d,a,left,b,low,cols,rows,result.cells,step});
        result.cells+=cols*rows;
        result.total+=peak.score/total;
        if(int(result.patches.size())>=o.panels)break;
    }
    return result;
}
}
