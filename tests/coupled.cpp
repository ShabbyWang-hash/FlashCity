// Check the arrowhead solve against the original weighted equations.
#include "scene.cpp"
#include <cassert>
#include <random>
int main(){
    using namespace tracks_lsq;
    std::mt19937 g(825);
    std::normal_distribution<double> noise;
    for(double gain:{0.,.47,.99,1.}){
        int m=6;
        X x(m+1),b(m+1),result(m+1);
        vector<System> a(m+1);
        vector<Coupling> cross(m);
        Vec ridge{};
        for(int i=0;i<N;++i)ridge[i]=.17+.03*i;
        for(int j=0;j<=m;++j)for(int i=0;i<N;++i){
            x[j][i]=noise(g);
            b[j][i]=x[j][i]*ridge[i];
        }
        for(int j=0;j<m;++j){
            for(int sample=0;sample<70;++sample){
                Vec u{},v{},s{},t{};
                for(int k=0;k<N;++k){u[k]=noise(g);v[k]=noise(g);}
                for(int k=0;k<Coupling::K;++k){s[k]=u[k]+.2*noise(g);t[k]=v[k]+.2*noise(g);}
                double w=.7+.2*noise(g);
                w=std::max(.05,w);
                a[j].plus(u,v,w);a[m].plus(s,t,w);
                cross[j].add(u,v,s,t,w*gain);
                b[j].add(w*(u.dot(x[j])+gain*s.dot(x[m])),u);
                b[j].add(w*(v.dot(x[j])+gain*t.dot(x[m])),v);
                b[m].add(w*(s.dot(x[m])+gain*u.dot(x[j])),s);
                b[m].add(w*(t.dot(x[m])+gain*v.dot(x[j])),t);
            }
            a[j].chol(ridge);
            cross[j].project(a[j],a.back());
        }
        a[m].chol(ridge);
        precondition(a,cross,b,result);
        for(int j=0;j<=m;++j)for(int k=0;k<N;++k)assert(std::abs(x[j][k]-result[j][k])<1.e-8);
    }
}
