// Each observation contributes at most one camera vote. Mass of missing
// measurements is deliberately kept in the denominator.
__device__ inline frustumvote::Hit probe(Grid g,Maps m,MomentOptions o,Camera c,int view,V look,V n,float height,V q,float cosine,float scale){
    float s=q.x/m.step-.5f,t=q.y/m.step-.5f;
    int ix=int(floorf(s)),iy=int(floorf(t));
    float mass=0;
    frustumvote::Acc a{};
    float sensor=m.step*q.z/(g.dx*c.fx);
    float range=o.probe_world+.6f*sensor;
    #pragma unroll
    for(int i=0;i<4;++i){
        int x=ix+(i&1),y=iy+(i>>1);
        if(unsigned(x)>=unsigned(m.w)||unsigned(y)>=unsigned(m.h))continue;
        float ds=s-x,dt=t-y;
        float radius=(ds*ds+dt*dt)/(o.probe_image*o.probe_image);
        float px=1.f/(1.f+radius*radius);
        mass+=px;
        int pos=(view*m.h+y)*m.w+x;
        float z=m.z[pos];
        if(z<m.zmin||z>m.zmax)continue;
        float weight=(.15f+.85f*cosine)*sat(m.conf[pos]*.66f);
        V ray=c.ray((x+.5f)*m.step,(y+.5f)*m.step);
        V delta=look+ray*z;
        float err=(height+z*ray.dot(n))/g.dx;
        float lateral=fmaxf(0.f,delta.norm2()/(g.dx*g.dx)-err*err);
        a.add(px,err,lateral,weight,scale,o.band+.2f,range);
    }
    return a.finish(mass,o.probe_peak,o.probe_occlusion);
}
