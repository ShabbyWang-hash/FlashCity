// A structural fit on a 4x coarser lattice. Uniform extrapolation is
// especially damaging in foliage. Here the signed field is continued only
// when centroids span two tangent directions and their plane predicts the
// observed normal directions. All distances are in fine voxel units.
//
// The fit minimizes point-to-plane residuals plus a normal alignment cost.
// Each observation adds a copy of (I - n n^T), scaled by the lever arm^2,
// to its uncentred second moment. A low weight for uncertain normals keeps
// the centroids authoritative. The second fit suppresses crossing sheets.
__device__ void add_frame(Stats& s,V n,float w){
    s.xx+=w*(1-n.x*n.x);s.yy+=w*(1-n.y*n.y);s.zz+=w*(1-n.z*n.z);
    s.xy-=w*n.x*n.y;s.xz-=w*n.x*n.z;s.yz-=w*n.y*n.z;
}
__global__ void structural(Grid g,const Parent* coarse,Model* models,MomentOptions o,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int b=i>>3,k=g.keys[b],ix=i&1,iy=(i>>1)&1,iz=(i>>2)&1;
    float cut=sq(o.radius2),inv=1.f/cut;
    V n{},col{};
    float conf=0,h=0;
    int r=o.pyramid;
    #pragma unroll 1
    for(int j=0;j<o.form_steps;++j){
        Stats s{};
        V color{};
        float frame_mass=0;
        #pragma unroll 1
        for(int z=-r;z<=r;++z)for(int y=-r;y<=r;++y)for(int x=-r;x<=r;++x){
            int peer=parent(g,k,b,ix+x,iy+y,iz+z);
            if(peer<0)continue;
            Parent v=coarse[peer];if(v.w<.003f)continue;
            V d=V{float(4*x),float(4*y),float(4*z)}+v.p;
            float d2=d.norm2();
            if(d2>=cut)continue;
            float w=fminf(v.w,24.f)*sq(1.f-d2*inv);
            float align=v.n.norm2();
            if(j){
                float e=n.dot(d)+h;
                float error=sq(e/o.band2)+fmaxf(0.f,.85f-v.n.dot(n))*2;
                w/=1.f+error*error;
            }
            s.add(d,v.n,w);
            float fw=w*o.form_arm*o.form_arm*align;
            add_frame(s,v.n*rsqrtf(.0001f+align),fw);
            frame_mass+=fw;
            color=color+unpack(v.rgb)*w;
        }
        float res,span;
        n=s.solve(res,span);
        h=-n.dot(s.mu);
        float iw=1.f/fmaxf(s.w,.0001f);
        float drift=fmaxf(0.f,s.mu.norm2()-h*h);
        float agreement=n.dot(s.eye)*iw;
        float margin=sat((agreement-o.reliable)/(1.f-o.reliable));
        // Remove the normal regularizer from the span estimate. A single
        // dominant cell must never be allowed to authorize an infinite plane.
        float width=fmaxf(0.f,span-.5f*frame_mass*iw);
        float evidence=sat(s.w/o.mass2)*sat(width/o.form_span);
        float uncertainty=sq(res/sq(o.form_sigma))+sq(drift/sq(o.span2));
        conf=margin*evidence/(1.f+uncertainty);
        col=color*iw;
    }
    models[i]={n,h,col,conf};
}
// Correct only components along the smooth consensus normal. A tangent
// discontinuity or disagreeing offset preserves the fine measurement.
__global__ void guide(Grid g,const Model* field,const Sample* measured,Plane* planes,int count,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Plane p=planes[i];
    if(p.quality<.0001f)return;
    int at=p.origin,b=at/BS,k=g.keys[b];
    int x=at&7,y=(at>>3)&7,z=(at>>6)&7;
    int bx=((x+2)>>2)-1,by=((y+2)>>2)-1,bz=((z+2)>>2)-1;
    V pos=measured[i].p+p.n*p.delta+V{float(x-1-bx*4),float(y-1-by*4),float(z-1-bz*4)};
    float sum=0.f,delta=0.f,second=0.f;
    V normal{};
    #pragma unroll
    for(int c=0;c<8;++c){
        int a=c&1,d=(c>>1)&1,e=c>>2;
        int peer=parent(g,k,b,bx+a,by+d,bz+e);
        if(peer<0)continue;
        Model f=field[peer];if(f.w<.001f)continue;
        float ca=f.n.dot(p.n);if(ca<.4f)continue;
        V q=pos-V{float(a*4),float(d*4),float(e*4)};
        float w=f.w*sat(1.f-.25f*fabsf(q.x))*sat(1.f-.25f*fabsf(q.y))*sat(1.f-.25f*fabsf(q.z));
        float offset=f.n.dot(q)+f.d;
        float u=sq(offset/o.form_limit)+fmaxf(0.f,1.f-ca)*3.f;
        w/=1.f+u*u;
        sum+=w;normal=normal+f.n*w;delta-=w*offset;
        second+=w*offset*offset;
    }
    if(sum<.001f)return;
    float gain=o.form_gain*sat(sum*1.9f);
    V axis=(p.n*(1.f-gain)+normal.unit()*gain).unit();
    // Dense sites can constrain height more strongly than tilt. A
    // regularized precision ratio bounds the translation along the new
    // normal. Direction and position have independent error scales.
    float precision=p.quality/(p.quality+o.strength);
    float trust=plane_disagreement::trust(delta/sum,second/sum,normal*(1.f/sum),o.form_radius,o.form_noise);
    float damping=trust*o.form_height/(1.f+o.form_precision*precision);
    float offset=p.delta*p.n.dot(axis)+gain*damping*delta/sum;
    planes[i].quality*=1.f+o.form_evidence*gain*(1.f-precision);
    planes[i].delta=fminf(o.plane_range,fmaxf(-o.plane_range,offset));
    planes[i].n=axis;
}
