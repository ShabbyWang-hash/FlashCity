// A second scale of tangent estimation. Stereoscopic triangulation is noisy
// along the viewing direction. At each cell, a small neighborhood tests the
// original tangent against neighboring oriented intersections.
//
// For two samples on a circle the chord is perpendicular to the sum of
// outward normals. Biasing the estimate toward this condition preserves
// curved ridges better than flattening the neighborhood onto its mean.
// A large discrepancy in either radial distance or slope limits transport.
__global__ void reconcile(Grid g,Address a,int count,const Sample* s,const Plane* input,
                          Plane* result,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Plane p=input[i];
    if(p.quality<.0001f){result[i]=p;return;}
    int at=p.origin,b=at/BS,k=g.keys[b];
    int ix=at&7,iy=(at>>3)&7,iz=(at>>6)&7;
    Sample self=s[i];
    V center=self.p+p.n*p.delta;
    float spatial=-.5f/(o.shape_spread*o.shape_spread);
    float ib=1.f/(o.shape_band*o.shape_band),ia=2.f/(o.shape_angle*o.shape_angle);
    float mass=0.f,radial=0.f,arc=0.f,variance=0.f;
    int h=o.shape_radius;
    V normal{};
    Stats m{};
    #pragma unroll 1
    for(int z=-h;z<=h;++z)for(int y=-h;y<=h;++y)for(int x=-h;x<=h;++x){
        int cell=neighbour(g,k,b,ix+x,iy+y,iz+z);
        if(cell<0)continue;
        int j=a.at(cell);
        if(j<0)continue;
        Plane f=input[j];
        if(f.quality<.0001f)continue;
        float ca=p.n.dot(f.n);
        if(ca<.035f)continue;
        V d=V{float(x),float(y),float(z)}+(s[j].p+f.n*f.delta-center);
        float A=d.dot(p.n),B=d.dot(f.n);
        float chord=.5f*(A+B);
        float e=(o.shape_mode&1)?chord*chord:.5f*(A*A+B*B);
        float angle=ia*(1.f-ca);
        float r=(e*ib+angle);
        float w=(f.quality/(1.f+.15f*f.quality))*__expf(d.norm2()*spatial);
        w/=(1.f+r*r);
        mass+=w;
        normal=normal+f.n*w;
        radial+=w*A;arc+=w*chord;
        variance+=w*chord*chord;
        if(o.shape_mode&2)m.add(d,f.n,w);
    }
    float iw=1.f/fmaxf(.0001f,mass);
    V avg=normal*iw;
    float trust=sat(mass/(mass+o.anchor*self.weight+.00001f)-.001f);
    float gain=o.shape*trust;
    float confidence=avg.norm2();
    if(o.layers)gain*=layers::diffusion(layers::fraction(p.residual,p.cover,o.layer_scale),confidence,o);
    if(o.shape_mode&4)gain*=sat((confidence-.52f)*2.4f);
    if(o.shape_mode&2){
        float res,sup;
        V n=m.solve(res,sup);
        float k=sat((sup-.065f)*3.f)*sat((n.dot(avg)-.55f)*2.6f);
        avg=avg*(1.f-k)+n*k;
    }
    V n=(p.n+(avg-p.n)*fminf(1.f,gain)).unit();
    float shift=((1.f-o.curvature)*radial+o.curvature*arc)*iw;
    // Components of an adjustment orthogonal to the tangent normal would
    // move a footprint across an object edge. Update the normal offset only.
    float delta=(p.delta+gain*shift)*p.n.dot(n);
    p.n=n;p.delta=fmaxf(-o.plane_range,fminf(o.plane_range,delta));
    if(o.shape_mode&8){
        float consensus=sat((mass-p.quality/(1.f+.15f*p.quality))*.25f);
        float reliability=sat((confidence-.58f)*2.5f)*consensus/(1.f+variance*iw*ib);
        p.quality*=.3f+1.45f*reliability;
    }
    p.residual=variance*iw;
    p.cover=confidence;
    result[i]=p;
}
