// Reproject the actual source tangent planes into the reference camera.
// Their intersection with a ray is analytic and can also supply both
// derivatives. All competitors read the same, immutable source snapshots.
struct TransferOptions {
    float tolerance,gain,free,trust,stop;
    int stride;
};
struct TransferVote {
    float weight,objections;
    V consensus;
    Plane candidate;
    float quality;
    __device__ float energy(TransferOptions q,float photo)const{
        float mass=weight/(1.f+q.free*objections/(1.f+weight));
        return photo+q.gain*__log2f(1.f+mass);
    }
};
template<bool collect>
__device__ TransferVote transfer_vote(Level l,const Plane* input,int v,float u,float t,Plane p,TransferOptions q) {
    TransferVote vote{};
    if(!(p.r>l.rlow && p.r<l.rhigh))return vote;
    #pragma unroll 1
    for(int j=0;j<l.ncheck;++j){
        Warp w=l.warps[v*l.ncheck+j];
        V a=w.origin+w.du*u+w.dv*t;
        V h=a+w.baseline*p.r;
        float iz=__frcp_rn(h.z),x=h.x*iz,y=h.y*iz;
        if(h.z<.25f || x<0 || x>=l.iw || y<0 || y>=l.ih)continue;
        int sx=int(x/l.step),sy=int(y/l.step);
        Plane other=input[l.index(w.src,sx,sy)];
        if(!(other.score>.04f && other.r>l.rlow && other.r<l.rhigh))continue;
        float r=other.at(x-(sx+.5f)*l.step,y-(sy+.5f)*l.step);
        float jac=r*w.baseline.z+other.dx*(w.baseline.x-x*w.baseline.z)+other.dy*(w.baseline.y-y*w.baseline.z);
        float denom=1.f-jac;
        if(denom<.18f || denom>5.f)continue;
        float diff=(r*h.z-p.r)/denom;
        float e=diff/(p.r*q.tolerance);
        float score=fminf(1.f,other.score);
        if(e< -2.f)vote.objections+=score;
        if(fabsf(e)>4.f)continue;
        float mass=score/(1.f+7.f*e*e);
        if(fabsf(e)<=1.25f)vote.weight+=mass;
        if constexpr(collect){
            // For Q the homogeneous inverse depth chart of the source,
            // r=(Q dot A)/(1-Q dot B), with H=A+rB. Its derivatives with
            // respect to u,v use only the two columns of dA.
            float dx=(r*w.du.z+other.dx*(w.du.x-x*w.du.z)+other.dy*(w.du.y-y*w.du.z))/denom;
            float dy=(r*w.dv.z+other.dx*(w.dv.x-x*w.dv.z)+other.dy*(w.dv.y-y*w.dv.z))/denom;
            if(fabsf(e)<=1.25f)vote.consensus=vote.consensus+V{diff,dx,dy}*mass;
            float quality=other.score/(1.f+e*e*.25f);
            if(quality>vote.quality){
                vote.candidate={p.r+diff,dx,dy,0};vote.quality=quality;
            }
        }
    }
    return vote;
}
template<bool experimental>
__global__ void transfer(Level l,const Plane* input,Plane* output,TransferOptions opts,int sweep){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    int i=l.index(v,x,y);
    float u=(x+.5f)*l.step,t=(y+.5f)*l.step;
    Plane initial=input[i],best=initial;
    TransferVote start=transfer_vote<true>(l,input,v,u,t,initial,opts);
    if(opts.stop>0 && start.weight>opts.stop && initial.score>.7f){output[i]=initial;return;}
    Photo<experimental> ref;ref.init(l,u,t,v);
    best.score=ref.score(l,best,v);
    float score=start.energy(opts,best.score);
    float support=start.weight;
    int stride=(sweep&1)?1:max(1,opts.stride);
    #pragma unroll 1
    for(int j=0;j<(opts.stride?6:2);++j){
        Plane proposal;
        if(j==0){
            if(start.weight<.04f)continue;
            float mix=1.f/(1.f+start.weight);
            proposal={initial.r+mix*start.consensus.x,(initial.dx+start.consensus.y)*mix,
                (initial.dy+start.consensus.z)*mix,0.f};
        }else if(j==1){
            if(start.quality<=0)continue;
            proposal=start.candidate;
        }else{
            int direction=(j-2)+4*(sweep&1);
            int dx=dirx[direction]*stride,dy=diry[direction]*stride;
            if(unsigned(x+dx)>=l.w||unsigned(y+dy)>=l.h)continue;
            proposal=input[i+dx+dy*l.w].shift(-dx*l.step,-dy*l.step);
        }
        if(!(proposal.r>l.rlow && proposal.r<l.rhigh))continue;
        proposal.score=ref.score(l,proposal,v);
        TransferVote other=transfer_vote<false>(l,input,v,u,t,proposal,opts);
        float value=other.energy(opts,proposal.score);
        if(value>score){score=value;support=other.weight;best=proposal;}
    }
    best.score=fmaxf(best.score,fminf(opts.trust,.35f*support));
    output[i]=best;
}
