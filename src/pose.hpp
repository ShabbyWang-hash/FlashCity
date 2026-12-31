#pragma once
#include "core.hpp"

// No track or trained model required. Estimate overlap from two loose shells
// of reference rays. This also rejects cameras that share a center (orthogonal
// crops of a panorama) and therefore cannot constrain depth.
inline float candidate_weight(const Camera& ref,const Camera& other,float depth,int w,int h,float angle){
    V delta=ref.center-other.center;
    if(delta.norm2()<depth*depth*.0001f || delta.norm2()>depth*depth*6.25f)return 0.f;
    float total=0.f;
    for(float ratio:{.65f,1.65f}) {
        float z=depth*ratio;
        for(int k=0;k<5;++k) {
            float x=k?(.5f+((k&1)?.29f:-.29f)):.5f;
            float y=k?(.5f+((k<=2)?.29f:-.29f)):.5f;
            V ray=ref.ray(x*w,y*h);
            V point=ray*z+delta;
            V q=other.rotate(point);
            if(q.z<z*.2f || q.z>z*2.4f)continue;
            float u=q.x*other.fx/q.z+other.cx,v=q.y*other.fy/q.z+other.cy;
            if(u<0||u>w||v<0||v>h)continue;
            float cos=ray.dot(point)/std::sqrt(ray.norm2()*point.norm2());
            if(cos<.5f)continue;
            float sin=std::sqrt(std::max(0.f,1.f-cos*cos));
            float baseline=std::min(1.f,sin/angle)*std::min(1.f,.40f/std::max(.001f,sin));
            float scale=std::min(q.z/z,z/q.z);
            total+=baseline*scale*(k?1.f:1.7f);
        }
    }
    return total;
}

// Near a common focus, M1's two wide reference shells can both miss
// the most informative pair. Integrate angular support through a slab around
// the optical axis intersection instead, including the focus itself.
inline float focal_overlap(const Camera& ref,const Camera& peer,float hint,int w,int h,float parallax){
    float score=0.f;
    for(float d:{.79f,1.f,1.21f}){
        for(int j=0;j<9;j++){
            V p=ref.world((.5f+.29f*(j%3-1))*w,(.5f+.29f*(j/3-1))*h,hint*d);
            V q=peer.project(p);
            if(q.z<=.15f*hint||q.x<0||q.y<0||q.x>w||q.y>h)continue;
            V a=(ref.center-p).unit(),b=(peer.center-p).unit();
            float cos=a.dot(b);
            if(cos<.42f)continue;
            float sin=std::sqrt(std::max(0.f,1.f-cos*cos));
            float theta=sin/parallax;
            float ratio=hint*d/q.z;
            float angle=std::min(1.f,theta)*std::pow(std::max(1.f,theta*.89f),-.85f);
            float scale=std::min(ratio,1.f/ratio);
            score+=angle*scale*cos*(j==4?1.75f:1.f)*(d==1.f?1.35f:1.f);
        }
    }
    return score*.35f;
}
inline void pose_graph(Scene& s,const Options& o){
    float hint=o.hint>0?o.hint:std::max(o.zmin,o.zmax*.5f);
    int n=s.n();
    s.sources.resize(n*o.ncheck);
    s.median.assign(n,hint);
    #pragma omp parallel for num_threads(o.threads)
    for(int i=0;i<n;++i){
        vector<std::pair<float,int>> scores;
        scores.reserve(n);
        for(int j=0;j<n;++j)if(j!=i) {
            auto& c=s.cams[i];
            auto& d=s.cams[j];
            float w=candidate_weight(c,d,hint,s.w,s.h,o.parallax);
            if(o.focal_graph>0.f)
                w+=(focal_overlap(c,d,hint,s.w,s.h,o.parallax)-w)*o.focal_graph;
            scores.emplace_back(-w,j);
        }
        std::partial_sort(scores.begin(),scores.begin()+o.ncheck,scores.end());
        for(int k=0;k<o.ncheck;++k)s.sources[i*o.ncheck+k]=scores[k].second;
    }
}

// Budget the image decode itself. Coverage is in pose space, with orientation
// measured as a displacement at a representative scene depth. Only eligible
// training poses enter selection. Output remains in original image-ID order.
struct PosePoint {
    V p,d;
    float distance(PosePoint q)const{return (p-q.p).norm2()+(d-q.d).norm2();}
};
inline void select_cameras(Scene& s,vector<int>& index,const Options& o){
    const int n=s.n();
    int m=o.camera_budget?o.camera_budget:std::max(1,int(std::lround(n*o.view_fraction)));
    if(m>=n)return;
    require(m>o.ncheck,"Selected too few cameras for --ncheck");
    vector<int> chosen;
    chosen.reserve(m);
    if(o.selection==1){
        for(int i=0;i<m;++i)chosen.push_back(int((2LL*i+1)*n/(2LL*m)));
    }else{
        const float radius=o.view_direction*(o.hint>0?o.hint:(o.zmin+o.zmax)*.5f);
        vector<PosePoint> coords;
        PosePoint mean{};
        for(auto& cam:s.cams){
            PosePoint a{cam.center,cam.rz*radius};
            mean.p=mean.p+a.p*(1.f/n);
            mean.d=mean.d+a.d*(1.f/n);
            coords.push_back(a);
        }
        vector<float> cost(n,1.e38f);
        vector<int> label(n);
        // Begin at the medoid, then include the least well covered pose.
        int k=0;
        for(int i=1;i<n;++i)if(mean.distance(coords[i])<mean.distance(coords[k]))k=i;
        for(int j=0;j<m;++j){
            chosen.push_back(k);
            int next=-1;
            cost[k]=-1;
            label[k]=j;
            for(int i=0;i<n;++i){
                float d=coords[i].distance(coords[k]);
                if(d<cost[i]){cost[i]=d;label[i]=j;}
                if(next<0 || cost[i]>cost[next])next=i;
            }
            k=next;
        }
        // Recenter clusters at observed poses, limiting the disproportionate
        // influence of isolated peripheral views in a farthest-point cover.
        int rounds=o.selection==4?3:o.selection==3?1:0;
        for(int iter=0;iter<rounds;++iter){
            if(iter>0){
                std::fill(cost.begin(),cost.end(),1.e38f);
                for(int j=0;j<m;++j){cost[chosen[j]]=-1;label[chosen[j]]=j;}
                for(int i=0;i<n;++i)if(cost[i]>=0)for(int j=0;j<m;++j){
                    float d=coords[i].distance(coords[chosen[j]]);
                    if(d<cost[i]){cost[i]=d;label[i]=j;}
                }
            }
            vector<PosePoint> sums(m);
            vector<int> counts(m);
            for(int i=0;i<n;++i){
                auto& q=sums[label[i]];
                q.p=q.p+coords[i].p;q.d=q.d+coords[i].d;++counts[label[i]];
            }
            for(int j=0;j<m;++j){
                sums[j].p=sums[j].p*(1.f/counts[j]);sums[j].d=sums[j].d*(1.f/counts[j]);
            }
            for(int i=0;i<n;++i){
                int j=label[i];
                if(sums[j].distance(coords[i])<sums[j].distance(coords[chosen[j]]))chosen[j]=i;
            }
        }
    }
    std::sort(chosen.begin(),chosen.end());
    require(std::adjacent_find(chosen.begin(),chosen.end())==chosen.end(),"Duplicate selected camera");
    vector<int> remap(n,-1);
    for(int i=0;i<m;++i){
        int j=chosen[i];
        remap[j]=i;
        if(i!=j){
            s.cams[i]=s.cams[j];
            s.names[i]=std::move(s.names[j]);
        }
    }
    s.cams.resize(m);s.names.resize(m);s.skipped=n-m;
    for(int& id:index)if(id>=0)id=remap[id];
}
