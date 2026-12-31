// Bucket the real measurements into four view groups. Each group keeps
// one camera with high confidence, good incidence and modest disagreement.
struct Picks {
    int id[4];float score[4];
    __device__ void insert(int view,float merit,V dir,V n,Sample s,int mode){
        int slot=view&3;
        if(mode==2){
            V a=n.cross(fabsf(n.x)>.68f?V{0,1,0}:V{1,0,0}).unit();
            V rel=dir-s.eye;
            slot=(rel.dot(a)>0)+2*(rel.dot(n.cross(a))>0);
        }else if(mode==3){
            slot=(unsigned(view)*2654435761u)>>30;
        }
        #pragma unroll
        for(int j=0;j<4;++j)if(j==slot&&merit>score[j]){
            score[j]=merit;id[j]=view+1;
        }
    }
};
template<int K>
__global__ void relocate(Grid g,Maps m,Plane* planes,const Sample* obs,const ushort4* selected,
                         int count,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Plane f=planes[i];
    if(f.quality<o.light_mass)return;
    ushort4 h=selected[i];
    if((h.x>0)+(h.y>0)+(h.z>0)+(h.w>0)<2)return;
    int ids[4]={h.x-1,h.y-1,h.z-1,h.w-1};
    V p=g.pos(g.coord(g.keys[f.origin/BS]),f.origin&511)+(obs[i].p+V{.5f,.5f,.5f})*g.dx;
    float center=f.delta,delta=f.delta;
    auto photo=radiometry::Photo{m.rgb,m.cw,m.ch,m.color_step};
    for(int step=0;step<o.light_steps;++step){
        V x=p+f.n*(delta*g.dx);
        auto r=radiometry::shift<K>(photo,m.cams,ids,x,f.n,g.dx,o.light_stride,o.light_dc,o.light_robust,o.light_noise);
        float d=delta-center+o.light_gain*r.distance;
        delta=center+fmaxf(-o.light_limit,fminf(o.light_limit,d));
        if(!step&&o.light_veto>0){
            f.quality/=1.f+r.trust*r.cost/sq(o.light_veto);
        }
    }
    f.delta=delta;
    planes[i]=f;
}
