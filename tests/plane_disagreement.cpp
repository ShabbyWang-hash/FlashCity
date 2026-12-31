#include "plane_disagreement.hpp"
#include <random>
#include <cassert>
#include <cstdio>
int main(){
    using namespace plane_disagreement;
    std::mt19937 gen(802);
    std::normal_distribution<float> sample;
    auto draw=[&](){return sample(gen);};
    // An antipodal 6-point cubature rule is exact on affine quadratics.
    float maximum=0;
    for(int it=0;it<12000;++it){
        V n[8],avg{};
        float delta[8],w[8];
        float radius=std::abs(draw());
        int m=1+gen()%8;
        float sum=0,a=0,b=0;
        for(int i=0;i<m;++i){
            n[i]=V{draw(),draw(),draw()}.unit();
            delta[i]=draw();w[i]=std::abs(draw());
            a+=w[i]*delta[i];b+=w[i]*delta[i]*delta[i];
            avg=avg+n[i]*w[i];sum+=w[i];
        }
        a/=sum;b/=sum;avg=avg*(1.f/sum);
        double truth=0;
        for(V xyz:{V{1,0,0},V{0,1,0},V{0,0,1}})for(int sign:{-1,1}){
            V u=xyz*(sign*std::sqrt(.6f)*radius);
            double mean=0;
            for(int i=0;i<m;++i)mean+=w[i]*(delta[i]+n[i].dot(u));
            mean/=sum;
            for(int i=0;i<m;++i){
                double d=delta[i]+n[i].dot(u)-mean;
                truth+=w[i]*d*d/(6*sum);
            }
        }
        float loss=energy(a,b,avg,radius);
        float frac=std::abs(loss-truth)/(1.+truth);
        maximum=std::max(maximum,frac);
        assert(frac<1.e-5f);
        float t=trust(a,b,avg,radius,.13f);
        assert(t>0&&t<=1);
        assert(t<=trust(a,b,avg,radius,.34f)+1.e-6f);
        assert(trust(a,b,avg,radius,0)==1.f);
    }
    printf("Variance of affine distance under solid-ball integration, max normalized residual %.7g\n",maximum);
}
