#include "pair_vote.hpp"
#include <cassert>
#include <random>
int main(){
    std::mt19937 r(6497);std::uniform_real_distribution<float> d(0,1);
    int hist[16]{};
    float worst=0;
    for(int i=0;i<4000;i++){
        float x=d(r),y=d(r),z[4]={d(r),d(r),d(r),d(r)};
        float expected=(z[0]*(1-x)+z[1]*x)*(1-y)+(z[2]*(1-x)+z[3]*x)*y;
        for(int k=0;k<2;k++){
            double mean=0;
            for(int j=0;j<512;j++){
                auto q=pair_vote::sample(-1,-1,x,y,k,(j+.5f)/512.f);
                for(int t=0;t<2;t++){
                    int a=q.column(t)+1,b=q.row(t)+1;
                    assert(a>=0&&a<=1&&b>=0&&b<=1&&q.weight(t)>=0);
                    mean+=q.weight(t)*z[b*2+a];
                }
            }
            worst=std::max(worst,float(fabs(expected-mean/512)));
        }
        for(int j=0;j<48;j++){
            float h=pair_vote::fraction(i,(i+j*17+1)%4000,j);
            assert(h>=0&&h<1);hist[int(h*16)]++;
        }
    }
    int low=*std::min_element(hist,hist+16),high=*std::max_element(hist,hist+16);
    printf("8000 random footprints, largest quadrature error %.6f, phase histogram range %d-%d\n",worst,low,high);
    assert(worst<1.f/1024+2.e-6f);
    assert(low>11000&&high<13000);
}
