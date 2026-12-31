// Optional one-step linear calibration of a COLMAP photo set. The unknowns
// are camera perturbations, not depth or radiance. Eliminate every track
// independently, apply the small Schur complement matrix-free, then discard
// the nuisance point offsets. No benchmark registration or masks are read.
#include "influence.hpp"
#include "image_support.hpp"
#include "projective.hpp"
namespace tracks_lsq {
constexpr int N=19,CHUNKS=16;
struct Vec {
    double a[N]{};
    double& operator[](int i){return a[i];}
    double operator[](int i)const{return a[i];}
    void add(double h,const Vec& b){for(int i=0;i<N;++i)a[i]+=h*b[i];}
    double dot(const Vec& v)const{
        double h=0;for(int i=0;i<N;++i)h+=a[i]*v[i];return h;
    }
};
using X=vector<Vec>;
struct System {
    double v[N][N]{};
    void plus(const Vec& a,const Vec& b,double w){
        for(int i=0;i<N;++i)for(int j=0;j<=i;++j)v[i][j]+=w*(a[i]*a[j]+b[i]*b[j]);
    }
    void chol(const Vec& ridge){
        for(int i=0;i<N;++i){
            v[i][i]+=ridge[i];
            for(int j=0;j<=i;++j){
                double d=v[i][j];for(int k=0;k<j;++k)d-=v[i][k]*v[j][k];
                v[i][j]=i==j?std::sqrt(std::max(1.e-9,d)):d/v[j][j];
            }
        }
    }
    Vec solve(Vec b)const{
        for(int i=0;i<N;++i){
            for(int j=0;j<i;++j)b[i]-=v[i][j]*b[j];
            b[i]/=v[i][i];
        }
        for(int i=N-1;i>=0;--i){
            for(int j=i+1;j<N;++j)b[i]-=v[j][i]*b[j];
            b[i]/=v[i][i];
        }
        return b;
    }
};
#include "coupled.hpp"
#include "coarse_solve.hpp"
struct Row {
    V a,b;
    float x,y,h,iz,rx,ry,weight;
    int camera;
    float uline=0,vline=0,full=0;
    // δR, δt, row-dependent rotation, local focal drift, common lens.
    // Coordinates are normalized. Both residuals use the original fx.
    void jacobian(Vec& u,Vec& v,Vec& gx,Vec& gy)const{
        double f=full*h;
        u={{1+x*x,x*y,-y,iz,0,-x*iz,h+f*x*x,f*x*y,-h*y,x,h*iz,0,-x*h*iz,uline}};
        v={{x*y,1+y*y,x,0,iz,-y*iz,f*x*y,h+f*y*y,h*x,y,0,h*iz,-y*h*iz,vline}};
        double d=x*x+y*y;
        // Slow focus change, aspect drift, and quadratic row motion.
        u[14]=x*d;u[15]=x;u[16]=h*h;u[18]=-y*h*h;
        v[14]=y*d;v[15]=-y;v[17]=h*h;v[18]=x*h*h;
        gx={{x,0,1,0,x*d,uline,2*x*y,d+2*x*x,x*d*d}};
        gy={{0,y,0,1,y*d,vline,d+2*y*y,2*x*y,y*d*d}};
    }
    template<class Number> void evaluate(const X& p,Number& u,Number& v)const{
        auto& t=p[camera];
        auto& g=p.back();
        double d=x*x+y*y;
        double r=x*t[0]+y*t[1]-iz*t[5]+t[9]+d*(g[4]+d*g[8])+2*(x*g[7]+y*g[6])
                +h*(full*(x*t[6]+y*t[7])-iz*t[12]);
        r+=d*t[14];
        double a=t[2]+h*t[8]+h*h*t[18],readout=g[5]+t[13];
        u=t[0]+iz*t[3]+h*(t[6]+iz*t[10])+x*(r+g[0]+t[15])-y*a+g[2]+d*g[7]+uline*readout+h*h*t[16];
        v=t[1]+iz*t[4]+h*(t[7]+iz*t[11])+y*(r+g[1]-t[15])+x*a+g[3]+d*g[6]+vline*readout+h*h*t[17];
    }
    void central(const X& p,float& u,float& v)const{
        auto& t=p[camera];auto& g=p.back();
        double r=x*t[0]+y*t[1]-iz*t[5]+t[9];
        u=t[0]+iz*t[3]+x*(r+g[0])-y*t[2]+g[2];
        v=t[1]+iz*t[4]+y*(r+g[1])+x*t[2]+g[3];
    }
    void transpose(double u,double v,X& out)const{
        Vec& t=out[camera];
        Vec& g=out.back();
        double z=u*x+v*y,r=v*x-u*y;
        t[0]+=u+x*z;t[1]+=v+y*z;t[2]+=r;t[3]+=iz*u;t[4]+=iz*v;t[5]-=iz*z;
        t[6]+=h*(u+full*x*z);t[7]+=h*(v+full*y*z);t[8]+=h*r;t[9]+=z;
        t[10]+=h*iz*u;t[11]+=h*iz*v;t[12]-=h*iz*z;
        double d=x*x+y*y,re=uline*u+vline*v;
        t[13]+=re;
        t[14]+=d*z;t[15]+=x*u-y*v;t[16]+=h*h*u;t[17]+=h*h*v;t[18]+=h*h*r;
        g[0]+=x*u;g[1]+=y*v;g[2]+=u;g[3]+=v;g[4]+=d*z;
        g[5]+=re;g[6]+=2*y*z+d*v;g[7]+=2*x*z+d*u;g[8]+=d*d*z;
    }
};
struct Block {
    V a,b,c;
    int first,last;
    bool test;
    V apply(V rhs)const{return {a.dot(rhs),b.dot(rhs),c.dot(rhs)};}
    void factor(const vector<Row>& data,float pin){
        V x{},y{},z{};
        for(int i=first;i<last;++i){
            Row w=data[i];
            x=x+w.a*(w.a.x*w.weight)+w.b*(w.b.x*w.weight);
            y=y+w.a*(w.a.y*w.weight)+w.b*(w.b.y*w.weight);
            z=z+w.a*(w.a.z*w.weight)+w.b*(w.b.z*w.weight);
        }
        float lambda=std::max(1.e-8f,(x.x+y.y+z.z)*pin);
        x.x+=lambda;y.y+=lambda;z.z+=lambda;
        V u=y.cross(z),v=z.cross(x),w=x.cross(y);
        float r=1.f/std::max(1.e-24f,x.dot(u));
        a=u*r;b=v*r;c=w*r;
    }
};
#include "point_inverse.hpp"
struct Fit {
    vector<PointInverse> precise;
    int cameras,jobs;
    vector<Row> data;
    vector<Block> tracks;
    vector<plane_ties::Group> facets;
    vector<V> motion;
    void structure(const Options& o,const vector<Camera>& cams,float fx){
        Timer timer;
        vector<plane_ties::Sample> cloud;
        vector<float> depths;
        cloud.reserve(tracks.size());
        for(int j=0;j<int(tracks.size());++j){
            auto& t=tracks[j];
            if(t.test||t.last-t.first<4)continue;
            auto& a=data[t.first];auto& c=cams[a.camera];
            float z=1.f/a.iz;
            V p=c.center+c.unrotate({a.x,a.y,1.f})*z;
            depths.push_back(z);
            float mass=0;
            for(int i=t.first;i<t.last;++i)mass+=data[i].weight;
            cloud.push_back({p,j,std::min(1.f,mass*.32f)});
        }
        if(depths.size()<64)return;
        auto mid=depths.begin()+depths.size()/2;
        std::nth_element(depths.begin(),mid,depths.end());
        float unit=*mid/fx;
        plane_ties::Finder search{{},fx,unit*o.cal_thick,unit*o.cal_width,o.cal_flat,o.cal_join,o.cal_planes,o.cal_split};
        facets=search.solve(std::move(cloud));
        int total=0;
        for(auto& g:facets)total+=g.links.size();
        if(total)motion.resize(tracks.size());
        std::printf("plane_groups %zu tied %d depth %.6f elapsed %.6f\n",facets.size(),total,*mid,timer.elapsed());
    }
    float half_x=1,half_y=1;
    vector<vector<std::pair<int,float>>> by_image;
    vector<System> pre;
    vector<Coupling> cross;
    X diag,sol;
    // Optional sensor priors. Target *square pixels* in the supplied
    // sensor frame. All focal corrections are expressed in fx units.
    double square=0,ratio=1,delta=0;
    double scale_prior=1;
    // Use a mean squared angular residual. Each track with L projections
    // leaves approximately 2L - 3 scalar observations after elimination.
    // The state already includes a factor of fx. For a fixed nominal
    // optical noise in pixels, scale the per-camera prior accordingly.
    double angular_scale(double fx)const{
        double count=0;
        for(const auto& t:tracks)if(!t.test)count+=t.last-t.first-1.5;
        return std::max(1.,count)/(cameras*fx*fx);
    }
    Vec temporal{};
    vector<float> link;
    void rig(const Options& o,const vector<Camera>& cams,double fx,double fy){
        ratio=fy/fx;delta=fy-fx;
        square=o.cal_square;
        for(int j=0;j<N;++j)temporal[j]=(j<6?o.cal_mount:
            (j==9||j==14||j==15)?o.cal_chain:o.cal_rate);
        // No smoothing across large gaps in the camera trajectory.
        link.resize(cameras+1);
        for(int i=1;i<cameras;++i){
            const Camera& a=cams[i-1];const Camera& b=cams[i];
            float shift=(a.center-b.center).norm()/std::max(.001f,o.hint);
            float turn=(a.rz-b.rz).norm()+(a.ry-b.ry).norm()*.35f;
            float d=shift*shift*16.f+turn*turn*14.f;
            link[i]=1.f/(1.f+d*d);
        }
    }
    vector<X> scratch;
    Fit(int n,int nt):cameras(n),jobs(std::min(nt,12)),pre(n+1),diag(n+1),sol(n+1),scratch(CHUNKS,X(n+1)){}
    void prepare(const Options& o){
        std::fill(pre.begin(),pre.end(),System{});
        if(o.cal_modes)precise.resize(tracks.size());
        else precise.clear();
        #pragma omp parallel for num_threads(jobs) schedule(static)
        for(size_t i=0;i<tracks.size();++i){
            if(precise.empty()||tracks[i].test)tracks[i].factor(data,o.cal_pin);
            else precise[i]=PointInverse::factor(tracks[i],data,o.cal_pin);
        }
        for(auto& g:facets)g.factor(tracks);
        for(int i=0;i<=cameras;++i){
            auto& d=diag[i];
            for(int j=0;j<N;++j){
                if(i==cameras){
                    if(j==5)d[j]=(o.cal_flags&4)?o.cal_speed:1.e12;
                    else if(j>=6)d[j]=(o.cal_flags&32)&&j<=8?o.cal_lens:1.e12;
                    else d[j]=(o.cal_flags&2)?o.cal_lens:1.e9;
                }else if(j>=14){
                    int bit=j==14?1:j==15?2:4;
                    d[j]=(o.cal_local&bit)?o.cal_drift:1.e12;
                }else if(j==13)d[j]=(o.cal_flags&64)?o.cal_speed:1.e12;
                else if(j>=10)d[j]=(o.cal_flags&16)?o.cal_speed:1.e12;
                else if(j>=6)d[j]=o.cal_flags&1?o.cal_row*(j==9?1.8:1.):1.e9;
                else d[j]=o.cal_pose;
                if(o.angular_prior&&d[j]<1.e8)d[j]*=scale_prior;
            }
        }
        // Accumulate the preconditioner independently for each frame.
        // For the shared distortion parameters use fixed-order partial sums.
        if(by_image.empty()){
            by_image.resize(cameras);
            vector<int> sizes(cameras,0);
            for(const auto& a:data)++sizes[a.camera];
            for(int j=0;j<cameras;++j)by_image[j].reserve(sizes[j]);
            for(auto& t:tracks)if(!t.test){
                float factor=1.f-1.5f/(t.last-t.first);
                for(int i=t.first;i<t.last;++i)by_image[data[i].camera].emplace_back(i,factor);
            }
        }
        vector<System> common(cameras);
        cross.assign(o.cal_couple>0?cameras:0,Coupling{});
        #pragma omp parallel for num_threads(jobs) schedule(static)
        for(int i=0;i<cameras;++i){
            image_support::Footprint support;
            for(auto item:by_image[i]){
                auto& a=data[item.first]; Vec u,v,x,y;
                a.jacobian(u,v,x,y);
                if(o.cal_support>0)support.add(a.x/half_x,a.y/half_y,a.weight*item.second);
                pre[i].plus(u,v,a.weight*item.second);common[i].plus(x,y,a.weight*item.second);
                if(o.cal_couple>0)cross[i].add(u,v,x,y,(a.weight*item.second)*double(o.cal_couple));
            }
            if(!link.empty())for(int j=0;j<N;++j)
                pre[i].v[j][j]+=(link[i]+link[i+1])*temporal[j];
            if(o.cal_support>0){
                // Same prior strength for a given evidence level, independent
                // of input ordering, image dimensions and camera category.
                double factor=support.multiplier(o.cal_support);
                for(int k=0;k<N;++k)diag[i][k]*=factor;
            }
            pre[i].chol(diag[i]);
            if(o.cal_couple>0)cross[i].project(pre[i],common[i]);
        }
        for(const auto& c:common)for(int j=0;j<N;++j)for(int k=0;k<=j;++k)pre.back().v[j][k]+=c.v[j][k];
        pre.back().v[0][0]+=square;
        pre.back().v[1][0]-=square*ratio;
        pre.back().v[1][1]+=square*ratio*ratio;
        pre.back().chol(diag.back());
    }
    // Parallelized by fixed track blocks. Combine in fixed order even
    // when the SSD reader changes the number of available CPU workers.
    void apply(const X* x,X& y){
        int n=tracks.size();
        #pragma omp parallel for num_threads(jobs) schedule(static)
        for(int k=0;k<CHUNKS;++k){
            X& dst=scratch[k];
            std::fill(dst.begin(),dst.end(),Vec{});
            for(int j=int64_t(n)*k/CHUNKS;j<int64_t(n)*(k+1)/CHUNKS;++j){
                auto& t=tracks[j];if(t.test)continue;
                if(!precise.empty()){
                    XYZ u=precise[j].distribute(t,data,x,dst);
                    if(!facets.empty())motion[j]=u.as_float();
                    continue;
                }
                V rhs{};
                float u[24],v[24];
                for(int i=t.first;i<t.last;++i){
                    auto& a=data[i];
                    float p=a.rx,q=a.ry;
                    if(x)a.evaluate(*x,p,q);
                    u[i-t.first]=p;v[i-t.first]=q;
                    rhs=rhs+(a.a*p+a.b*q)*a.weight;
                }
                V change=t.apply(rhs);
                if(!facets.empty())motion[j]=change;
                for(int i=t.first;i<t.last;++i){
                    auto& a=data[i];
                    float p=u[i-t.first]-a.a.dot(change);
                    float q=v[i-t.first]-a.b.dot(change);
                    a.transpose(a.weight*p,a.weight*q,dst);
                }
            }
        }
        if(!facets.empty()){
            // For each plane eliminate its free offset and two tilts. As
            // in the base solve use fixed chunks and ordered reductions.
            #pragma omp parallel for num_threads(jobs) schedule(static)
            for(int k=0;k<CHUNKS;++k){
                X& dst=scratch[k];
                for(size_t j=k;j<facets.size();j+=CHUNKS){
                    const auto& plane=facets[j];
                    V tilt=plane.plane(motion,x==nullptr);
                    for(auto& a:plane.links){
                        const Block& point=tracks[a.track];
                        float height=motion[a.track].dot(plane.n)+(x?0.f:a.target);
                        V pull=a.lift*(a.weight*(height-tilt.dot(a.phi)));
                        for(int i=point.first;i<point.last;++i){
                            const auto& r=data[i];
                            r.transpose(r.weight*pull.dot(r.a),r.weight*pull.dot(r.b),dst);
                        }
                    }
                }
            }
        }
        for(int i=0;i<=cameras;++i){
            Vec s{};
            if(x)for(int j=0;j<N;++j)s[j]=diag[i][j]*(*x)[i][j];
            for(int k=0;k<CHUNKS;++k)s.add(1.,scratch[k][i]);
            y[i]=s;
        }
        if(square){
            double r=square*(x?x->back()[0]-ratio*x->back()[1]:delta);
            y.back()[0]+=r;y.back()[1]-=ratio*r;
        }
        if(x && !link.empty())for(int i=1;i<cameras;++i)for(int j=0;j<N;++j){
            double v=temporal[j]*link[i]*((*x)[i][j]-(*x)[i-1][j]);
            y[i][j]+=v;y[i-1][j]-=v;
        }
    }
    static double dot(const X& a,const X& b){
        double d=0;
        for(int i=0;i<int(a.size());++i)d+=a[i].dot(b[i]);
        return d;
    }
    void robust(const Options& o){
        // Error after the nuisance change to each feature has been
        // eliminated. An observation rejected by the original pinhole
        // model is allowed to recover under the improved camera.
        #pragma omp parallel for num_threads(jobs) schedule(static)
        for(size_t k=0;k<tracks.size();++k){
            auto& t=tracks[k];if(t.test)continue;
            float x[24],y[24];
            V rhs{};
            for(int i=t.first;i<t.last;++i){
                auto& a=data[i];float u,v;
                a.evaluate(sol,u,v);
                u=a.rx-u;v=a.ry-v;
                x[i-t.first]=u;y[i-t.first]=v;
                rhs=rhs+(a.a*u+a.b*v)*a.weight;
            }
            V shift=t.apply(rhs);
            for(int i=t.first;i<t.last;++i){
                auto& a=data[i];
                float u=x[i-t.first]-a.a.dot(shift),v=y[i-t.first]-a.b.dot(shift);
                float e=u*u+v*v;
                if(o.cal_exclude>0)e=influence::energy(t,a.a,a.b,a.weight,u,v,o.cal_exclude,o.cal_delete);
                e/=o.cal_residual*o.cal_residual;
                float next=1.f/(1.f+e);
                a.weight=a.weight+(next-a.weight)*o.cal_irls;
            }
        }
    }
    void solve(const Options& o){
        for(int round=0;round<o.cal_rounds;++round){
            if(round)robust(o);
            iteration(o,round);
        }
    }
#include "deformation.inc"
#include "similarity_units.inc"
    void iteration(const Options& o,int round){
        X r(cameras+1),z(r),p(r),q(r);
        Timer elapsed;prepare(o);double prep=elapsed.elapsed();apply(nullptr,r);
        if(round){
            apply(&sol,q);
            for(int i=0;i<=cameras;++i)r[i].add(-1.,q[i]);
        }
        CoarseSolve coarse;
        X buffer;
        if(o.cal_modes){
            Timer tick;
            coarse.build(coarse_modes(o),[&](const X& a,X& b){apply(&a,b);});
            coarse.initial(sol,r);
            if(o.inspect)std::printf("coarse_%d %zu %.7f\n",round,coarse.z.size(),tick.elapsed());
        }
        coarse.apply(pre,cross,r,z,buffer);
        p=z;
        double old=dot(z,r),start=old;
        for(int j=0;j<o.cal_iterations&&old>std::max(1.e-10,start*1.e-8);++j){
            apply(&p,q);
            double divisor=dot(p,q);if(!(divisor>1.e-12))break;
            double alpha=old/divisor;
            for(int i=0;i<=cameras;++i){
                sol[i].add(alpha,p[i]);r[i].add(-alpha,q[i]);
            }
            coarse.apply(pre,cross,r,z,buffer);
            double m=dot(z,r);
            double beta=m/old;
            for(int i=0;i<=cameras;++i){z[i].add(beta,p[i]);p[i]=z[i];}
            old=m;
        }
        if(o.inspect)std::printf("bundle_stage_%d %.7f %.7f\n",round,prep,elapsed.elapsed()-prep);
    }
    void validate(const vector<Film>* films=nullptr,float sx=0,float sy=0,float ax=1,float ay=1,float bx=0,float by=0)const{
        // Independent tracks are never used to estimate camera increments.
        for(int after=0;after<2;++after){
            vector<float> errors;
            for(auto& t:tracks)if(t.test){
                V rhs{};
                float u[24],v[24];
                for(int i=t.first;i<t.last;++i){
                    auto& a=data[i];
                    float p=0,q=0;if(after)a.evaluate(sol,p,q);
                    if(after&&films){
                        a.central(sol,p,q);
                        float x=(a.x-bx)/ax,y=a.h;
                        float z[10]={1,x,y,x*y,x*x-.25f,y*y-.25f,x*x*x,y*y*y,x*x*y,x*y*y};
                        auto& film=(*films)[a.camera];
                        for(int k=0;k<10;++k){p+=film.x[k]*z[k]/sx;q+=film.y[k]*z[k]/sy;}
                    }
                    u[i-t.first]=a.rx-p;v[i-t.first]=a.ry-q;
                    rhs=rhs+(a.a*(a.rx-p)+a.b*(a.ry-q))*a.weight;
                }
                V change=t.apply(rhs);
                for(int i=t.first;i<t.last;++i){
                    auto& a=data[i];
                    float x=u[i-t.first]-a.a.dot(change),y=v[i-t.first]-a.b.dot(change);
                    errors.push_back(std::sqrt(x*x+y*y));
                }
            }
            if(!errors.empty()){
                std::sort(errors.begin(),errors.end());
                std::printf("calibration_%s %zu %.7g %.7g %.7g\n",after?(films?"projected":"test"):(films?"reference":"base"),errors.size(),
                            errors[errors.size()/4],errors[errors.size()/2],errors[errors.size()*9/10]);
            }
        }
    }
};
#include "readout.hpp"
#include "gauge.hpp"

// The camera graph has already been fixed by the input poses. Delay this
// solve until the normal RGB transfer finishes and reuse that same buffer.
static void refine_tracks(Scene& s,const Options& o,Fit& f,Intr sensor,const unsigned char* pixels){
    float sx=float(s.w)/sensor.w,sy=(float(s.h)/sensor.h)*(sensor.fy/sensor.fx);
    vector<keypatch::Patch> samples(f.data.size());
    for(auto& t:f.tracks)for(int i=t.first;i<t.last;++i){
        const auto& r=f.data[i];
        auto& c=s.cams[r.camera];
        float x=c.cx+c.fx*r.x+sx*r.rx;
        float y=c.cy+c.fy*r.y+sy*r.ry;
        V d=c.unrotate({r.x,r.y,1.f}).unit();
        samples[i]={x,y,r.camera,t.first,t.test?t.first:t.last,r.a*c.fx,r.b*c.fy,d};
    }
    vector<keypatch::Estimate> offsets(samples.size());
    keypatch::calculate(s,pixels,o.keypatch,samples,offsets);
    int used=0;
    double energy=0,weight=0;
    for(size_t i=0;i<offsets.size();++i){
        auto e=offsets[i];
        if(!(e.w>.0001f))continue;
        auto& r=f.data[i];
        r.rx+=e.x/sx;r.ry+=e.y/sy;
        r.weight*=1.f+o.keypatch.boost*(e.w/(.5f+e.w));
        energy+=e.x*e.x+e.y*e.y;
        weight+=e.w;++used;
    }
    std::printf("patch_samples %d total %zu rms_px %.6f support %.6f\n",
                used,samples.size(),std::sqrt(energy/std::max(used,1)),weight/std::max(used,1));
}

static void apply_calibration(Scene& s,const Options& o,Fit& f,Intr sensor,Timer clock){
    float fx=sensor.fx,fy=sensor.fy,cx=sensor.cx,cy=sensor.cy;
    float sx=float(s.w)/sensor.w,sy=float(s.h)/sensor.h;
    if(o.cal_square||o.cal_chain||o.cal_rate||o.cal_mount)f.rig(o,s.cams,fx,fy);
    if(o.cal_planes)f.structure(o,s.cams,fx);
    f.half_x=.5f*sensor.w/fx;f.half_y=.5f*sensor.h/fy;
    if(o.angular_prior){
        f.scale_prior=f.angular_scale(fx);
        if(o.inspect)std::printf("angular_prior %.8g\n",f.scale_prior);
    }
    f.solve_in_frame(o,s.cams,o.cal_unit?s.radius/o.cal_unit:1.f);
    if(o.cal_frame>0)gauge::fix(o,s,f);
    if(o.inspect)f.validate();
    s.films.resize(s.n());
    auto g=f.sol.back();
    float gain=o.film_weight;
    // Convert the shared cubic radial term and per-view row terms to
    // the same polynomial as the lighter independent sensor correction.
    float ax=.5f*sensor.w/fx,bx=ax-cx/fx;
    float ay=.5f*sensor.h/fy,by=ay-cy/fy;
    if(o.cal_flags>3){
        project_motion(s,f,o,fx,sx,sy*fy/fx,ax,ay,bx,by);
        if(o.inspect)f.validate(&s.films,sx,sy*fy/fx,ax,ay,bx,by);
        std::printf("motion_readout %.8g radial2 %.7g decenter %.7g %.7g\n",g[5],g[8],g[6],g[7]);
    }
    float max_pose=0,max_focal=0;
    for(int i=0;i<s.n();++i){
        auto& c=s.cams[i];
        const auto& d=f.sol[i];
        V angle{float(-d[1]),float(d[0]),float(d[2])},u{float(d[3]),float(d[4]),float(d[5])};
        require(std::isfinite(angle.norm2()+u.norm2()+d[9]+g[4])&&angle.norm()<100.f&&u.norm()<(o.cal_unit?.08f*fx*s.radius:100.f),"Unsafe calibration shift");
        max_pose=std::max(max_pose,angle.norm());
        float k=gain/fx;
        c.center=c.center-c.unrotate(u)*k;
        V a=c.rx+(c.rz*angle.y-c.ry*angle.z)*k;
        V b=c.ry+(c.rx*angle.z-c.rz*angle.x)*k;
        c.rx=a.unit();c.rz=c.rx.cross(b).unit();c.ry=c.rz.cross(c.rx);
        c.t=c.rotate(c.center)*(-1.f);
        c.fx+=gain*sx*(g[0]+d[9]);c.fy+=gain*sy*(fy/fx)*(g[1]+d[9]);
        c.cx+=gain*sx*g[2];c.cy+=gain*sy*(fy/fx)*g[3];
        max_focal=std::max(max_focal,float(std::abs(d[9])));
        if(o.cal_flags>3)continue;
        Film l{};
        float r=g[4],a0=bx*bx+by*by,a1=2*ax*bx,a2=2*ay*by;
        l.x[0]=r*bx*a0;l.x[1]=r*(bx*a1+ax*a0);l.x[2]=r*bx*a2+d[6]-by*d[8];
        l.x[3]=r*ax*a2;l.x[4]=r*(bx*ax*ax+ax*a1);l.x[5]=r*bx*ay*ay-ay*d[8];
        l.x[6]=r*ax*ax*ax;l.x[9]=r*ax*ay*ay;
        l.y[0]=r*by*a0;l.y[1]=r*by*a1;l.y[2]=r*(by*a2+ay*a0)+d[7]+bx*d[8];
        l.y[3]=r*ay*a1+ax*d[8];l.y[4]=r*by*ax*ax;l.y[5]=r*(by*ay*ay+ay*a2);
        l.y[7]=r*ay*ay*ay;l.y[8]=r*ay*ax*ax;
        l.x[0]+=.25f*(l.x[4]+l.x[5]);l.y[0]+=.25f*(l.y[4]+l.y[5]);
        for(int j=0;j<10;++j){l.x[j]*=sx;l.y[j]*=sy*fy/fx;}
        s.films[i]=l;
    }
    s.film_count=f.data.size();s.film_time=clock.elapsed();
    std::printf("bundle_tracks %zu obs %zu max_rot_px %.6g max_focus_px %.6g common %.6g %.6g %.6g %.6g %.6g elapsed %.5g\n",
                f.tracks.size(),f.data.size(),max_pose,max_focal,g[0],g[1],g[2],g[3],g[4],s.film_time);
}
static void calibrate(Scene& s,const Options& o,const std::map<int,Intr>& ks,const vector<Photo>& photos,
                      const vector<int>& index,const fs::path& dir){
    Timer clock;
    require(ks.size()==1,"Shared calibration needs one sensor");
    Intr sensor=ks.begin()->second;
    float fx=sensor.fx,fy=sensor.fy,cx=sensor.cx,cy=sensor.cy;
    SparseFile file(dir/"points3D.bin",o.map_tracks),images(dir/"images.bin",o.map_tracks);
    vector<const Photo*> photo(s.n());
    for(auto& p:photos)if(index[p.id]>=0)photo[index[p.id]]=&p;
    Fit f(s.n(),o.threads);
    unsigned budget=o.cal_budget;
    f.data.reserve(budget*5);f.tracks.reserve(budget);
    Cursor b{file.data(),file.data()+file.size()};
    uint64_t total=b.read<uint64_t>();
    unsigned stride=std::max(1u,unsigned(total/budget));
    for(uint64_t j=0;j<total;++j){
        require(b.end-b.p>=51,"Truncated track data");
        b.p+=8;
        V point{float(b.read<double>()),float(b.read<double>()),float(b.read<double>())};
        b.p+=3;
        float err=float(b.read<double>());
        uint64_t n=b.read<uint64_t>();
        require(n<=uint64_t(b.end-b.p)/8&&std::isfinite(err+point.norm2()),"Invalid track");
        if(n<3||err>3.f||j%stride){b.p+=8*n;continue;}
        Block t{};t.first=int(f.data.size());
        t.test=o.hold_ties&&(j/stride)%5==3;
        int used=std::min(24,int(n));
        for(int r=0;r<used;++r){
            auto at=b.p+(n*r/used)*8;
            unsigned id,feat;
            std::memcpy(&id,at,4);std::memcpy(&feat,at+4,4);
            if(id>=index.size()||index[id]<0)continue;
            int i=index[id];
            const auto& p=*photo[i];
            require(feat<p.nobs,"Feature index outside photo");
            auto row=images.data()+p.data+24ull*feat;
            double px,py;
            std::memcpy(&px,row,8);std::memcpy(&py,row+8,8);
            Camera c=s.cams[i];
            V q=c.camera(point);
            if(!(q.z>.00001f))continue;
            float iz=1.f/q.z,x=q.x*iz,y=q.y*iz;
            float dx=(px-cx)-fx*x,dy=((py-cy)/fy-y)*fx;
            float err2=dx*dx+dy*dy;
            if(!(err2<36.f))continue;
            float w=1.f/((1.f+.5f*err*err)*(1.f+err2/(o.cal_loss*o.cal_loss)));
            float h=(y*fy+cy)*(2.f/sensor.h)-1.f;
            Row obs{(c.rx-c.rz*x)*iz,(c.ry-c.rz*y)*iz,x,y,h,iz,dx,dy,w,i};
            if(o.cal_flags>3)set_motion(obs,s.cams,fx,o.cal_flags);
            f.data.push_back(obs);
        }
        b.p+=8*n;
        t.last=int(f.data.size());
        if(t.last-t.first<3)f.data.resize(t.first);
        else f.tracks.push_back(t);
    }
    if(o.ray_graph&&f.data.size()<128)return; // underdetermined solve, zero prior mean
    require(f.data.size()>=128,"Too few observations to estimate calibration");
    if(!o.keypatch.passes){
        apply_calibration(s,o,f,sensor,clock);
    }else{
        s.patch_solve=[fit=std::move(f),sensor](Scene& target,const Options& cfg,const unsigned char* pixels)mutable{
            Timer timing;
            refine_tracks(target,cfg,fit,sensor,pixels);
            apply_calibration(target,cfg,fit,sensor,timing);
        };
    }
}
}
