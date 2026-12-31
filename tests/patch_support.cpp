#include "patch_support.hpp"
#include <cassert>
#include <random>
int main(){
    using namespace patch_support;
    using std::abs;
    MomentOptions o;
    Summary one{};
    one.add(10,245,103,130,.8f,3);
    assert(one.likelihood(0,1,o)==0);
    Summary aligned{},uniform{},mixed{};
    for(int i=0;i<14;++i){
        aligned.add(10+i,60+i,92+i,30+i,.8f,2);
        uniform.add(62,62,62,62,.8f,2);
        if(i%2)mixed.add(10,60,92,30,.8f,2);
        else mixed.add(90,40,8,70,.8f,2);
    }
    assert(aligned.correlation()>.99f&&mixed.correlation()<0);
    assert(uniform.correlation()==0&&uniform.likelihood(.7f,.9f,o)==.7f);
    assert(mixed.likelihood(.7f,.9f,o)<.4f);
    std::mt19937 g(1892);
    double worst=0;
    for(int trials=0;trials<8000;++trials){
        Summary t{};
        int n=2+g()%26;
        float a[27][4],m[27];
        double total=0,den=0;
        for(int i=0;i<n;++i){
            float sum=0;
            for(float& u:a[i]){u=g()%256;sum+=u;}
            m[i]=.1f+(g()%90)*.01f;
            auto& p=a[i];t.add(p[0],p[1],p[2],p[3],m[i],4);
            float len=64;
            for(float& x:p){x-=sum*.25f;len+=x*x;}
            for(float& x:p)x/=std::sqrt(len);
            for(int j=0;j<i;++j){
                for(int k=0;k<4;++k)total+=p[k]*a[j][k]*m[i]*m[j];
                den+=m[i]*m[j];
            }
        }
        worst=std::max(worst,abs(total/den-t.correlation()));
    }
    assert(worst<3.e-6);printf("8000 patch groups, maximum pairwise difference %.9g\n",worst);
}
