// Two radii over the same list of measured sites. The wide footprint
// fills uncertain cells at a concavity in coverage. Penalize one-sided
// extrapolation using the tangential part of the mean support vector.
// Penalize mixing sheets using the variance of the signed projections.
struct Extension {
    Field wide;
    int x,y,z,second;
    __device__ void merge(V d,V n,float gain,float sd,unsigned rgb,float u){
        int w=rnd(256.f*fminf(16.f,gain*sq(1.f-u)));
        if(!w)return;
        wide.w+=w;wide.d+=rnd(w*32.f*sd);
        wide.nx+=rnd(w*n.x*16.f);wide.ny+=rnd(w*n.y*16.f);wide.nz+=rnd(w*n.z*16.f);
        wide.r+=w*(rgb&255);wide.g+=w*((rgb>>8)&255);wide.b+=w*(rgb>>16);
        x+=rnd(d.x*(8*w));y+=rnd(d.y*(8*w));z+=rnd(d.z*(8*w));
        second+=rnd(sd*sd*(16*w));
    }
    __device__ Field select(Field a,MomentOptions o)const{
        if(wide.w<=0)return a;
        float inv=1.f/wide.w;
        V dir=V{float(wide.nx),float(wide.ny),float(wide.nz)}*(inv/16.f);
        float coherence=dir.norm2();
        if(coherence<sq(o.coherence))return a;
        V mean=V{float(x),float(y),float(z)}*(inv/8.f);
        float tangent=fmaxf(0.f,mean.norm2()-sq(mean.dot(dir))/fmaxf(.001f,coherence));
        float bias=fmaxf(0.f,tangent-sq(o.margin));
        float sd=wide.d*(inv/32.f);
        float dispersion=fmaxf(0.f,second*(inv/16.f)-sd*sd);
        float cover=o.bridge*2.f/(1.f+sq(bias)+sq(dispersion/sq(o.limit)));
        float outer=cover*wide.w;
        float inner=a.w;
        if(inner>0){
            V f=V{float(a.nx),float(a.ny),float(a.nz)}*(1.f/(16.f*inner));
            if(f.norm2()<sq(o.coherence)){
                if(inner>=1024.f*o.strength)return a;
                inner=0;
            }else{
                float agree=f.dot(dir)*rsqrtf(fmaxf(.0001f,f.norm2()*coherence));
                float error=a.d/(32.f*inner)-sd;
                outer*=sat(1.55f*(agree-.22f))/(1.f+sq(error/o.limit));
            }
        }
        if(outer<1.f)return a;
        float frac=inner/(o.strength*512.f);
        float w=inner+outer/(1.f+frac);
        float blend=sat((1.f-frac)+o.soften)*outer/fmaxf(1.f,outer+inner*.25f);
        float h=inner>0?(1.f-blend)*w/inner:0;
        float k=inner>0?blend*w*inv:w*inv;
        return {rnd(w),rnd(h*a.d+k*wide.d),
            rnd(h*a.nx+k*wide.nx),rnd(h*a.ny+k*wide.ny),rnd(h*a.nz+k*wide.nz),
            rnd(h*a.r+k*wide.r),rnd(h*a.g+k*wide.g),rnd(h*a.b+k*wide.b)};
    }
};
// A broad cluster in foliage or at a narrow crease often has noisy tangent
// eigenvectors even though several real cameras agree on its depth.
// Shrink only the unreliable component toward the observed visibility cone.
__device__ void condition(V& n,float& shift,float& quality,V eye,float res,float cover,MomentOptions o){
    V axis=eye.unit();
    float r=sat((res/(.01f+cover)-.16f)*1.25f);
    float ridge=sat(1.f-cover/.20f);
    float gain=o.shrink*fmaxf(r,ridge);
    if(gain<=0)return;
    float w=sat((eye.norm2()-.05f)*1.4f);
    gain*=w;
    n=(n+(axis-n)*gain).unit();
    shift*=1.f-gain;
    quality=fmaxf(quality,o.retain*gain);
}
