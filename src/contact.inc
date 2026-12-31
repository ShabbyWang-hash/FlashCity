namespace constraints {
__device__ void impose(Grid g,int i,const Sample* samples,const Plane* planes,unsigned* votes,MomentOptions o){
    Plane p=planes[i];
    if(!(p.quality>.003f)||p.n.norm2()<.96f)return;
    int id=p.origin,brick=id/BS,offset=id%BS;
    float values[8];int indices[8];
    #pragma unroll
    for(int j=0;j<8;++j){
        int index=g.offset(brick,offset,j&1,(j>>1)&1,(j>>2)&1);
        if(index<0)return;
        float phi=g.cells[index].tsdf;
        if(phi==missing)return;
        values[j]=phi/g.dx;
        indices[j]=index;
    }
    V q=samples[i].p+V{.5f,.5f,.5f};
    V t{sat(q.x),sat(q.y),sat(q.z)};
    float anchor=o.contact_anchor*p.delta;
    auto model=contact::project(values,t,p.n,anchor,o);
    float confidence=p.quality/(o.contact_conf+p.quality);
    confidence/=1.f+sq(model.residual/o.contact_band);
    #pragma unroll
    for(int j=0;j<8;++j){
        float change=model.update(j,values,t,p.n,anchor,o);
        float w=(1.f-o.contact_center)+o.contact_center*fminf(1.f,4.f*contact::hat(t,j));
        unsigned v=contact::pack(change,w*confidence,o.contact_clip);
        if(v)atomicAdd(votes+indices[j],v);
    }
}
#ifndef T0_DIAGNOSTIC_CPU
__global__ void measure(Grid g,int count,const Sample* samples,const Plane* planes,unsigned* votes,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)impose(g,i,samples,planes,votes,o);
}
__global__ void move(Grid g,const unsigned* votes,MomentOptions o){
    int k=blockIdx.x*BS+threadIdx.x;
    unsigned v=votes[k];
    if(v)g.cells[k].tsdf+=g.dx*contact::unpack(v,o);
}
void apply(Grid g,int n,int count,const Sample* samples,const Plane* planes,MomentOptions o,Record& rec,Timer& t){
    Gpu<unsigned> scratch(size_t(n)*BS);
    for(int k=0;k<o.contact;++k){
        scratch.zero();
        measure<<<ceildiv(count,128),128>>>(g,count,samples,planes,scratch.p,o);
        move<<<n,BS>>>(g,scratch.p,o);
    }
    sync_gpu();rec.stage("contact_constraints",t);
}
#endif
}
