#pragma once
#include "crossing.hpp"
// Binary support on the *surface* graph. Two candidates are neighbors only
// where the signed zero contour crosses their shared face. Quantize the six
// lengths symmetrically so that the local update is an exact coordinate
// descent on a common perimeter energy, including across brick boundaries.
namespace contour {
using rootcheck::Sample;
HD float unit(float x){return fminf(1.f,fmaxf(0.f,x));}
HD int bias(unsigned word){return int(word>>24)-128;}
HD int length(unsigned word,int side){return int((word>>(4*side))&15u);}
HD unsigned encode(int value){return unsigned(128+value)<<24;}
HD int integer(float x){return int(floorf(x+.5f));}
struct Link {
    float length,score,worst;
};
// Face coordinates are shared by both sides. a at (0,0), b at (1,0),
// c at (0,1), d at (1,1). Use a common saddle cost for both
// possible pairings of four crossings. MC retains its original connectivity.
HD Link line(Sample a,Sample b,Sample c,Sample d,float threshold){
    float sx=0,sy=0,sum=0,qsum=0,lowest=1.f;
    int n=0;
    for(int j=0;j<4;++j){
        Sample p=j==0?a:j==1?c:j==2?a:b;
        Sample r=j==0?b:j==1?d:j==2?c:d;
        if((p.d>0)==(r.d>0))continue;
        float t=p.d/(p.d-r.d);
        float x=j<2?t:float(j-2),y=j<2?float(j):t;
        float q=p.q+t*(r.q-p.q);
        float score=(q-threshold)/(q+threshold);
        qsum+=score;lowest=fminf(lowest,score);
        sx+=x;sy+=y;sum+=x*x+y*y;
        n++;
    }
    if(n==0)return {0,0,1};
    // With two intersections, n * sum ||x||² - ||sum x||² is the
    // squared distance. Four intersections use the RMS span over all
    // pairs scaled by sqrt(3), an orientation-independent saddle cost.
    float sq=fmaxf(0.f,n*sum-sx*sx-sy*sy);
    float dist=sqrtf(n==2?sq:sq*.5f);
    return {dist,qsum/n,lowest};
}
HD unsigned graph(const Sample* c,const MomentOptions& o){
    float threshold=32.f*o.cross_mass;
    float data=0,weak=1;
    unsigned links=0;
    int total=0,average=0;
    for(int j=0;j<8;++j)average+=c[j].q;
    if(average<256.f*o.cross_average)return 0;
    #ifdef __CUDA_ARCH__
    #pragma unroll
    #endif
    for(int i=0;i<6;++i){
        int b=(i&1)<<(i>>1);
        int x=(i<2)?2:1,y=(i<4)?4:2;
        Link l=line(c[b],c[b+x],c[b+y],c[b+x+y],threshold);
        if(l.score==0.f&&l.worst==1.f)continue;
        int w=integer(10.f*l.length);
        w=w<1?1:w>15?15:w;
        total+=w;links|=unsigned(w)<<(i*4);
        data+=l.score*w;
        weak=fminf(weak,l.worst);
    }
    if(!total)return 0;
    float value=(1.f-o.contour_mixed)*data+o.contour_mixed*weak*total;
    return links|encode(integer(fmaxf(-127.f,fminf(127.f,value))));
}
HD bool initial(unsigned word,int mode){
    return word&&(mode==2||(mode==1&&bias(word)>=0));
}
HD bool choose(unsigned word,unsigned present,bool old,float penalty){
    if(!word)return false;
    int diff=0;
    for(int j=0;j<6;++j)diff+=length(word,j)*((present>>j)&1u?1:-1);
    float value=bias(word)+penalty*diff;
    return value>0||(value==0&&old);
}
}
