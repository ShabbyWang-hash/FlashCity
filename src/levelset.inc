// Evaluate visibility at a local root of the solved indicator. This test
// only controls new geometry. Unlike a volumetric inside/outside penalty,
// it cannot shift a supported wall toward the camera.
__device__ inline V differential(Grid g,const float2* field,int b,int j){
    float q=field[b*BS+j].x,v[3];
    #pragma unroll
    for(int k=0;k<3;++k){
        int l=adjacent(g,b,j,k,-1),r=adjacent(g,b,j,k,1);
        float a=l<0?q:field[l].x,c=r<0?q:field[r].x;
        v[k]=(c-a)/max(1,(l>=0)+(r>=0));
    }
    return {v[0],v[1],v[2]};
}
__device__ inline bool verify_root(Grid g,Maps m,const unsigned char* alpha,V p,V n,float response,
                                   float support,MomentOptions o,uchar4& paint){
    float empty=0,facing=0,confirm=0,squared=0,pass=0,visible=0;
    V mean{},eye{};
    float variance=0;
    for(int v=0;v<m.n;++v){
        Camera c=m.cams[v];V x=c.project(p);
        if(!rim::inside(x,m))continue;
        V dir=(c.center-p).unit();
        float cosine=n.dot(dir);
        if(alpha&&alpha[(v*m.ih+int(x.y))*m.iw+int(x.x)]<128){
            empty+=1;
            if(empty>o.level_mask)return false;
            continue;
        }
        if(cosine<.08f)continue;
        int a=min(m.w-1,int(x.x/m.step)),b=min(m.h-1,int(x.y/m.step));
        int j=(v*m.h+b)*m.w+a;
        float z=m.z[j],w=cosine*(.22f+.78f*cosine);
        if(z>m.zmin&&z<m.zmax){
            float e=(z-x.z)*cosine/g.dx;
            float s=sat(m.conf[j]*.74f);
            if(e< -o.level_band&&s>.22f)continue;
            pass+=w*s*sat(e/o.level_band-1.f);
            confirm+=w*s/(1.f+sq(e/(o.level_band*.68f)));
        }
        V tone=rim::color(m,x,v);
        mean=mean+tone*w;variance+=tone.norm2()*w;
        eye=eye+dir*w;
        facing=fmaxf(facing,cosine);
        squared+=w*w;visible+=w;
    }
    if(visible<.01f||facing<o.level_face)return false;
    float obs=visible*visible/(squared+.0001f);
    float span=sqrtf(fmaxf(0.f,visible*visible-eye.norm2())/fmaxf(.0001f,visible*visible-squared));
    if(obs<o.level_views||span<o.level_angle)return false;
    mean=mean*(1.f/visible);
    float var=fmaxf(0.f,(variance/visible-mean.norm2())*(1.f/3.f));
    if(pass>o.level_free*(1.f+confirm+visible*.135f))return false;
    float strength=response*sqrtf(fmaxf(.04f,support))*(1.f+sat(confirm*.36f));
    float noise=var/(o.level_color*o.level_color);
    if(strength<o.level_gradient*(1.f+noise))return false;
    paint=pack(mean);paint.w=0;
    return true;
}
__global__ void bounded(Grid g,Maps m,const unsigned char* alpha,const float2* field,MomentOptions o){
    int b=blockIdx.x,j=threadIdx.x,i=b*BS+j;
    Cell old=g.cells[i];
    bool has=old.tsdf!=missing;
    bool observed=has&&old.rgb.w;
    float2 q=field[i];
    if(!has&&q.y<o.flux_support)return;
    V grad=differential(g,field,b,j);
    float length=sqrtf(grad.norm2());
    float d=q.x/fmaxf(length,o.level_scale);
    if(has){
        float s=old.tsdf/g.dx;
        float diff=harmonic::limited(d-s,o.level_clip);
        float pin=observed?o.flux_retain:o.level_soft;
        float conf=observed?sat(float(old.rgb.w)/o.level_mass):1.f;
        float gain=(1.f-pin*conf)/(1.f+sq(s/o.flux_width));
        old.tsdf=(s+gain*diff)*g.dx;
        g.cells[i]=old;
        return;
    }
    if(fabsf(d)>3.5f||length<.0005f)return;
    V n=grad*(1.f/length);
    V x=g.pos(g.coord(g.keys[b]),j);
    V p=x-n*(d*g.dx);
    uchar4 rgb{};
    if(verify_root(g,m,alpha,p,n,length,q.y,o,rgb))g.cells[i]={d*g.dx,rgb};
}
