// Keep a separate bank of validated planes at a lower resolution. At
// finer levels the matching window may be too small to contain any signal.
// The bank is immutable and has no dependence on fine pass traversal order.
__global__ void bank_planes(const Plane* planes,Plane* prior,const float* z,const float* conf,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Plane p=planes[i];
    float d=z[i];
    prior[i]=d>0?Plane{1.f/d,p.dx,p.dy,conf[i]}:Plane{};
}
__global__ void recover(Level l,const Plane* input,const Plane* prior,int spacing,float strength,
                        int mode,float* z,float* conf){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    float current=conf[i];
    if(current>0&&(mode<3||current>2.2f))return;
    float u=(x+.5f)*l.step,t=(y+.5f)*l.step;
    int px=int(u/spacing),py=int(t/spacing),w=(l.iw+spacing-1)/spacing,h=(l.ih+spacing-1)/spacing;
    int sx=u>(px+.5f)*spacing?1:-1,sy=t>(py+.5f)*spacing?1:-1;
    float best=0,depth=0;
    Plane guide=input[i];
    #pragma unroll 1
    for(int j=0;j<(mode==1?1:4);++j) {
        int a=px+sx*(j&1),b=py+sy*(j>>1);
        if(a<0||b<0||a>=w||b>=h)continue;
        Plane p=prior[(v*h+b)*w+a];
        if(p.score<=0)continue;
        float dx=u-(a+.5f)*spacing,dy=t-(b+.5f)*spacing;
        float r=p.at(dx,dy);
        if(r<=l.rlow||r>=l.rhigh)continue;
        // Guard against crossing into a different surface at silhouettes.
        float weight=p.score/(1.f+3.f*(dx*dx+dy*dy)/(spacing*spacing));
        float e=(guide.r-r)/r;
        float agree=1.f/(1.f+e*e*16000.f);
        if(mode>=2) weight*=.5f+.5f*agree;
        if(mode==4&&guide.score>.6f&&fabsf(e)>.015f)continue;
        if(weight>best){best=weight;depth=1.f/r;}
    }
    if(best*strength>current) {
        z[i]=depth;
        conf[i]=strength*best;
    }
}
