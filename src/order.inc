namespace slope_order {
__device__ inline char4 pack_dir(V n){
    n=n.unit()*126.f;
    return make_char4(rnd(n.x),rnd(n.y),rnd(n.z),0);
}
__device__ inline V normal(char4 v){
    return V{float(v.x),float(v.y),float(v.z)}*(1.f/126);
}
// Quantize the accumulated *change*, never the observed distance.
// Every step uses a common majorizer per node. Frozen coefficients and
// alternating parity keep all read and written locations disjoint.
__device__ void update(Grid g,int b,int x,int y,int z,char4* guide,const MomentOptions& o){
    int i=b*BS+local(x,y,z);
    Cell a=g.cells[i];if(a.tsdf==missing)return;
    char4 m=guide[i];V n=normal(m);
    float inv=1.f/g.dx;
    ordering::Step h{};
    #pragma unroll
    for(int side=0;side<6;++side){
        int axis=side>>1,d=(side&1)?1:-1;
        int X=x+(axis==0?d:0),Y=y+(axis==1?d:0),Z=z+(axis==2?d:0);
        if(unsigned(X|Y|Z)>=8u){
            int3 c=g.coord(g.keys[b]);
            if(unsigned(c.x+(X>>3))>=unsigned(g.nx)||unsigned(c.y+(Y>>3))>=unsigned(g.ny)||
               unsigned(c.z+(Z>>3))>=unsigned(g.nz))continue;
        }
        int j=neighbour(g,g.keys[b],b,X,Y,Z);
        if(j<0||g.cells[j].tsdf==missing)continue;
        auto edge=ordering::edge(n,normal(guide[j]),axis,float(d),o);
        h.add(edge,(g.cells[j].tsdf-a.tsdf)*inv);
    }
    float mass=a.rgb.w*(o.cross_mass?1.f/96.f:1.f/24.f);
    int shift=rnd(h.solve(float(m.w)*(1.f/100.f),mass,o)*100.f);
    if(shift!=int(m.w)){
        g.cells[i].tsdf=a.tsdf+(shift-int(m.w))*(.01f*g.dx);
        guide[i].w=shift;
    }
}
#ifndef T0_DIAGNOSTIC_CPU
__global__ void pass(Grid g,char4* guide,MomentOptions o,int phase){
    int b=blockIdx.x,t=threadIdx.x;
    int y=(t>>2)&7,z=t>>5,x=2*(t&3)+((phase+y+z)&1);
    update(g,b,x,y,z,guide,o);
}
void run(Grid g,int n,char4* guide,MomentOptions o){
    for(int i=0;i<o.order;++i)
        for(int k=0;k<2;++k)pass<<<n,256>>>(g,guide,o,k);
}
#endif
}
