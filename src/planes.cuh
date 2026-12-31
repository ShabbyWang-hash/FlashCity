// Interleave log-depth samples across adjacent pixels. A few propagation
// passes share the local winners within a patch, yielding much finer effective
// sampling than a fixed, globally aligned sweep for the same number of tests.
template<bool experimental>
__global__ void sweep_planes(Level l,Plane* map,int count,float near,float far,bool seeded) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w || y>=l.h)return;
    int i=l.index(v,x,y);
    Photo<experimental> ref;
    ref.init(l,(x+.5f)*l.step,(y+.5f)*l.step,v);
    Plane best=seeded?map[i]:Plane{1.f/l.median[v],0.f,0.f,-1.f};
    Random random{mix(i+234745u)};
    float inv=1.f/near;
    float step=__log2f(near/far)/count;
    float offset=random.next();
    float f=1.f/l.cams[v].fx;
    #pragma unroll 1
    for(int j=0;j<count;++j){
        float r=inv*exp2f((j+offset)*step);
        float tilt=(j&1)?1.f:0.f;
        Plane p{r,r*random.noise()*f*tilt,r*random.noise()*f*tilt,-1.f};
        ref.offer(l,v,p,best);
    }
    map[i]=best;
}
