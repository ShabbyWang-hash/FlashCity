// A height estimate in an overlapping coarse surface frame. The distance
// of a sample from the coarse plane is invariant along a query's normal
// ray. Use this depth only for rejection and fit elevation in the two
// orthogonal (tangent) coordinates. With a constant frame, a common
// sample set and no support taper the field then has unit derivative
// along the normal. A bounded 3D outer taper limits the cost in practice.
namespace atlas {
struct Frame {V n;float height,trust;};
__device__ Frame lookup(Grid g,int at,const patches::Model* field,const MomentOptions& o){
    int b=at/BS,k=g.keys[b];
    int x=at&7,y=(at>>3)&7,z=(at>>6)&7;
    int u=(x+2)>>2,v=(y+2)>>2,r=(z+2)>>2;
    V d=V{float(x-4*u)+2.5f,float(y-4*v)+2.5f,float(z-4*r)+2.5f};
    V normal{};
    float total=0,sum=0,sum2=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        int a=j&1,c=(j>>1)&1,h=j>>2;
        int t=patches::parent(g,k,b,u+a-1,v+c-1,r+h-1);
        if(t<0)continue;
        auto m=field[t];
        if(m.w<.0001f)continue;
        V p=d-V{float(4*a),float(4*c),float(4*h)};
        float w=m.w*(4.f-fabsf(p.x))*(4.f-fabsf(p.y))*(4.f-fabsf(p.z))*(1.f/64.f);
        float height=m.d+m.n.dot(p);
        normal=normal+m.n*w;total+=w;sum+=w*height;sum2+=w*height*height;
    }
    float k0=1.f/fmaxf(.00001f,total);
    V n=normal*k0;
    float length=n.norm2(),height=sum*k0;
    float variance=fmaxf(0.f,sum2*k0-sq(height));
    float support=sat((length-.48f)*2.32f)*sat(total/o.atlas_conf);
    float trust=support/(1.f+variance/sq(o.band2));
    return {n.unit(),height,trust};
}
struct Regression {
    int mass,distance;
    radial::Fit fit;
    __device__ void add(Frame f,V d,float d2,V normal,float confidence,const MomentOptions& o,float delta=0,float sample=0){
        float h=d.dot(f.n);
        if(o.radial_fit){
            V raw=d+normal*(o.radial_raw*delta);
            h=raw.dot(f.n);
            float fraction=fmaxf(0.f,raw.norm2()-h*h)/sq(o.atlas_width);
            if(fraction>=1.f)return;
            float r=sat((sq(o.atlas_range)-d2)/(sq(o.atlas_range)*.46f));
            float t=sq((h-f.height)/o.atlas_band);
            float m0=confidence/(1.f+o.atlas_compress*confidence);
            float m1=fminf(3.f,.23f*sample*sample);
            float m=m0+(m1-m0)*o.radial_mass;
            float align=sat(.20f+.80f*normal.dot(f.n));
            float weight=m*sq(1.f-fraction)*r*(1.f-o.atlas_align*(1.f-align))/(1.f+t*t);
            fit.add(h,fraction,weight);
            return;
        }
        float u=fmaxf(0.f,d2-h*h);
        float w=sat(1.f-u/sq(o.atlas_width));
        float trim=sat((sq(o.atlas_range)-d2)/(sq(o.atlas_range)*.46f));
        float inlier=1.f/(1.f+sq(sq((h-f.height)/o.atlas_band)));
        float alignment=sat(.20f+.80f*normal.dot(f.n));
        float c=confidence/(1.f+o.atlas_compress*confidence);
        float q=c*sq(w)*trim*inlier*(1.f-o.atlas_align*(1.f-alignment));
        int m=rnd(2048.f*fminf(4.f,q));
        mass+=m;
        distance+=rnd(16.f*h*m);
    }
    __device__ void correct(Frame f,Field& x,const MomentOptions& o)const{
        int total=o.radial_fit?fit.w*8:mass;
        if(total<16||x.w<o.strength*512.f)return;
        float h=o.radial_fit?fit.predict(o.radial_gain,o.radial_ridge,o.radial_clip):distance/(16.f*mass);
        if(o.radial_fit)h=f.height+(h-f.height)*o.radial_contrast;
        float d=x.d/(32.f*x.w);
        float weight=f.trust*sat(total/(2048.f*o.atlas_support));
        float a=sat(1.5f-.5f*fabsf(f.height)/o.atlas_band);
        float change=(h-d)*weight*o.atlas_gain*a;
        x.d+=rnd(32.f*x.w*fmaxf(-o.atlas_clip,fminf(o.atlas_clip,change)));
    }
};
}
