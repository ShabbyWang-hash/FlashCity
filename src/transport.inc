// Local continuation of an oriented signed field. All distances in cells.
// For an edge (i,j), the line integral of the gradient predicts
// phi(i) = phi(j) + (i-j).(n_i+n_j)/2 to third order in edge length.
// Incomplete data: allow a weak site to become a measurement only when
// multiple independent incident edges predict compatible positions and
// orientations. Strong evidence remains anchored. Red/black updates are
// safe across brick boundaries because the brick edge has even length.
namespace transport {
__device__ inline char4 encode(V n,int measured){
    return make_char4(rnd(n.x*126.f),rnd(n.y*126.f),rnd(n.z*126.f),measured);
}
__device__ inline V decode(char4 n){
    return V{float(n.x),float(n.y),float(n.z)}*(1.f/126);
}
__device__ Cell start(Field a,MomentOptions o,char4* slope){
    Cell c{0,make_uchar4(0,0,0,0)};
    *slope=make_char4(0,0,0,0);
    if(!a.w)return c;
    float k=1.f/a.w;
    V n=V{float(a.nx),float(a.ny),float(a.nz)}*(k/16.f);
    if(n.norm2()<sq(o.coherence))return c;
    float w=a.w/(512.f*o.strength);
    if(w<.025f)return c;
    *slope=encode(n.unit(),w>=1.f?1:0);
    c.tsdf=a.d*(k/32.f);
    c.rgb=pack(V{float(a.r),float(a.g),float(a.b)}*k);
    c.rgb.w=min(255,int(128*fminf(w,2.f)));
    return c;
}
__global__ void advance(Grid g,char4* slopes,int phase,MomentOptions o){
    int b=blockIdx.x,t=threadIdx.x;
    int y=(t>>2)&7,z=t>>5,x=2*(t&3)+((phase+y+z)&1);
    int i=b*BS+local(x,y,z);
    Cell c=g.cells[i];
    bool known=c.rgb.w>0,valid=c.rgb.w>=128;
    if(valid && o.flow==0)return;
    char4 m=slopes[i];V n=decode(m);
    V direction{},color{};
    float w=0,v=0,vv=0;
    int used=0;
    float ib=1.f/sq(o.flow_band);
    #pragma unroll
    for(int h=0;h<6;++h){
        int s=(h&1)?1:-1;
        int dx=h<2?s:0,dy=(h==2||h==3)?s:0,dz=h>=4?s:0;
        int j=neighbour(g,g.keys[b],b,x+dx,y+dy,z+dz);
        if(j<0)continue;
        Cell p=g.cells[j];
        if(p.rgb.w<128)continue;
        V f=decode(slopes[j]);
        float cosine=n.dot(f);
        V d{float(dx),float(dy),float(dz)};
        float q=p.tsdf-(known?(n+f)*.5f:f).dot(d);
        float a=.5f+p.rgb.w*(1.f/510.f);
        if(known){
            if(cosine<o.flow_angle)continue;
            float cost=sq(q-c.tsdf)*ib+sq((1.f-cosine)*2.f);
            a/=1.f+cost*cost;
        }
        w+=a; v+=a*q; vv+=a*q*q;direction=direction+f*a;
        color=color+V{float(p.rgb.x),float(p.rgb.y),float(p.rgb.z)}*a;
        used|=1<<h;
    }
    if(w<.05f)return;
    float iw=1.f/w;
    V average=direction*iw;
    float mean=v*iw;
    float spread=fmaxf(0.f,vv*iw-mean*mean);
    float concentration=average.norm2();
    float agree=sat((concentration-.2f)*1.55f)/(1.f+spread*ib);
    if(!valid){
        float opposed=((used&(used>>1))&21)?.74f:0.f;
        float strength=((known?c.rgb.w*(1.f/128.f):0.f)+opposed+w)*agree;
        if(strength<o.flow_min||__popc(used)<2||fabsf(mean)>2.f)return;
        float mix=known?.64f:1.f;
        n=(n+(average-n)*mix).unit();
        c.tsdf+=mix*(mean-c.tsdf);
        if(!known)c.rgb=pack(color*iw);
        c.rgb.w=128;
    }else{
        float a=o.flow*agree*w/(w+(m.w?.02f*c.rgb.w:.4f));
        n=(n+(average-n)*a).unit();
        c.tsdf+=a*(mean-c.tsdf);
    }
    slopes[i]=encode(n,m.w);
    g.cells[i]=c;
}
__global__ void resolve(Grid g,const char4* slopes){
    int i=blockIdx.x*BS+threadIdx.x;
    Cell c=g.cells[i];
    c.tsdf=c.rgb.w>=128?c.tsdf*g.dx:missing;
    c.rgb.w=slopes[i].w?max(1,int(c.rgb.w)/8):0;
    g.cells[i]=c;
}
void run(Grid g,int n,char4* slopes,MomentOptions o){
    for(int pass=0;pass<o.transport;++pass)
        for(int phase=0;phase<2;++phase)
            advance<<<n,256>>>(g,slopes,phase,o);
    resolve<<<n,BS>>>(g,slopes);
}
}
