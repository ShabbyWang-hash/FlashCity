// Optional peer maps retain the whole fine level using two words per ray.
// Keep 15 explicit mantissa bits for inverse depth and fixed-point slopes
// relative to it. Release the previous level before allocating the output.
struct PeerMap {
    uint2* words;
    __device__ Plane operator[](int idx)const{
        uint2 p=words[idx];
        float r=__uint_as_float(p.x&~255u);
        float scale=r*(1.f/1048576.f);
        return {r,float(short(p.y))*scale,float(short(p.y>>16))*scale,float(p.x&255u)*(1.f/48.f)};
    }
};
__global__ void encode_peers(Level l,const Plane* in,PeerMap dst,int first){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    Plane p=in[l.index(v,x,y)];
    uint2 q{};
    if(p.r>l.rlow && p.r<l.rhigh && p.score>0){
        q.x=((__float_as_uint(p.r)+128u)&~255u) | unsigned(min(255,max(0,__float2int_rn(48.f*p.score))));
        float scale=1048576.f/p.r;
        unsigned dx=unsigned(min(32767,max(-32767,__float2int_rn(p.dx*scale))));
        unsigned dy=unsigned(min(32767,max(-32767,__float2int_rn(p.dy*scale))));
        q.y=(dx&65535u)|(dy<<16);
    }
    dst.words[l.index(v+first,x,y)]=q;
}
// One-word affine peer. Rebase the exponent against the near end of
// the inverse-depth range, preserving a 12-bit mantissa. Encode relative
// derivatives with a signed square root to concentrate resolution near
// fronto-parallel. Sixteen units of correlation correspond to one vote.
struct MicroPeer {
    unsigned* words;
    unsigned base;
    __device__ static float slope(int q){
        return float(q*abs(q))*(1.f/16384.f);
    }
    __device__ Plane operator[](int idx)const{
        return decode(words[idx]);
    }
    __device__ Plane decode(unsigned p)const{
        float r=__uint_as_float((base+(p & 131071u))<<11);
        int x=int(p<<5)>>27,y=int(p)>>27;
        return {r,r*slope(x),r*slope(y),float((p>>17)&31u)*(1.f/16.f)};
    }
    __device__ static unsigned encode(float x){
        int q=__float2int_rn(copysignf(sqrtf(fabsf(x))*128.f,x));
        return unsigned(min(15,max(-15,q)))&31u;
    }
};
__global__ void encode_micro(Level l,const Plane* in,MicroPeer dst,int first){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=l.w||y>=l.h)return;
    Plane p=in[l.index(v,x,y)];
    unsigned word=0;
    if(p.r>l.rlow && p.r<l.rhigh && p.score>0){
        unsigned depth=((__float_as_uint(p.r)+1024u)>>11)-dst.base;
        unsigned corr=unsigned(min(31,max(0,int(16.f*p.score))));
        word=depth|(corr<<17)|(MicroPeer::encode(p.dx/p.r)<<22)|(MicroPeer::encode(p.dy/p.r)<<27);
    }
    dst.words[l.index(v+first,x,y)]=word;
}
// Both the batch path (full-precision parents) and the peer path (all
// fine neighbors) accept the same robust reference-ray intersections.
template<int footprint,bool quad=false,bool designed=false,class Source,class Reference>
__global__ void validate_batch(Level previous, Level fine, Source parents, Reference refined,
                               float* packed, int first,RayFit fit) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z+first;
    if(x>=fine.w||y>=fine.h)return;
    Plane p=refined[fine.index(v-first,x,y)];
    float z,confidence;
    float u=(x+.5f)*fine.step,t=(y+.5f)*fine.step;
    if constexpr(footprint==0){
        check_plane(previous,parents,&z,&confidence,fit.votes,fit.tol,fit.photo,0,v,u,t,p);
    }else{
        float2 h=intersect_plane<footprint,quad,designed>(previous,parents,fit,p,u,t,v);
        z=h.x;confidence=h.y;
    }
    // One word per ray until the parent evidence has been retired. Rounding
    // to 15 explicit mantissa bits bounds relative depth error by 2^-16.
    unsigned raw=0;
    if(z>0 && isfinite(z))raw=((__float_as_uint(z)+128u)&~255u) |
            unsigned(min(255,max(1,__float2int_rn(40.f*confidence))));
    packed[fine.index(v,x,y)]=__uint_as_float(raw);
}
template<class Source,class Reference>
void validate_launch(dim3 grid,dim3 block,Level previous,Level fine,Source src,Reference ref,
                     float* packed,int first,RayFit fit){
    if(fit.mode==0)validate_batch<0><<<grid,block>>>(previous,fine,src,ref,packed,first,fit);
    else if(fit.mode==1)validate_batch<1><<<grid,block>>>(previous,fine,src,ref,packed,first,fit);
    else validate_batch<4><<<grid,block>>>(previous,fine,src,ref,packed,first,fit);
}
__global__ void split_depths(float* packed,float* confidence,int n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=unsigned(n))return;
    unsigned raw=__float_as_uint(packed[i]);
    packed[i]=__uint_as_float(raw&~255u);
    confidence[i]=(raw&255u)*(1.f/40.f);
}
template<bool experimental>
void subpixel(const Scene& s,Data& data,Depth& d,const Options& o,Record& rec,Level previous,Gpu<Plane>& parents) {
    Timer t;
    Level l=previous;
    l.step/=2;
    l.w=ceildiv(s.w,l.step);l.h=ceildiv(s.h,l.step);
    l.budget=o.subpixel_src?o.subpixel_src:l.budget;
    if(o.subpixel_window>0)l.window=o.subpixel_window;
    l.early=0;
    int k=std::max(data.rgb_step,l.step/2);
    l.scale=1.f/k;
    int batch=std::min(s.n(),o.subpixel_batch);
    size_t n=size_t(batch)*l.w*l.h;
    size_t pixels=size_t(s.n())*l.w*l.h;
    require(pixels<INT_MAX,"Too many pixels in the final level");
    Gpu<uint2> words(o.peers&&!o.micro_peers?pixels:0);
    Gpu<unsigned> compact(o.micro_peers?pixels:0);
    unsigned base=0;
    static_assert(sizeof(base)==sizeof(l.rlow));
    std::memcpy(&base,&l.rlow,sizeof(base));
    MicroPeer micro{compact.p,(base>>11)-1u};
    if(o.peers)rec.metric("peer_bytes",pixels*(o.micro_peers?4.:8.));
    PeerMap peers{words.p};
    RayFit fit{o.triangulate,o.votes,o.tolerance*o.subpixel_tol,o.photo,o.roundtrip,o.plane_gain,o.opposition,o.support_power};
    Gpu<unsigned char> plan;
    Gpu<unsigned> planned;
    if(o.design.weight>0.f){
        if(o.design.target>0.f){planned.resize(1);planned.zero();}
        design_gpu::schedule(previous,parents.p,plan,s.n(),o,planned.p);
        fit.plan=plan.p;
        rec.stage("vote_plan",t);
        if(planned.p){
            size_t tiles=plan.n/(o.vote_budget+1);
            rec.metric("vote_tile_mean",planned.at(0)/double(tiles));
        }
    }
    if(!o.peers)d.init(s.w,s.h,s.n(),l.step);
    {
        Tex texture;
        make_texture(texture,data,k,o.color,&o,l.step);
        Gpu<Plane> a(n),b(o.subpixel_passes?n:0);
        dim3 block(16,8);
        rec.stage("fine_allocate",t);
        for(int first=0;first<s.n();first+=batch){
            dim3 grid(ceildiv(l.w,block.x),ceildiv(l.h,block.y),std::min(s.n()-first,batch));
            if(o.fine_lift){
                if(o.shortlist.picks){
                    if(o.shortlist.exchange)proposals::launch<8>(grid,block,l,parents.p,previous.w,previous.h,a.p,first,o);
                    else proposals::launch<4>(grid,block,l,parents.p,previous.w,previous.h,a.p,first,o);
                }else if(o.info.bracket>0)switch(o.fine_patch){
                    case 5:parallax::lift<5><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,first);break;
                    case 9:parallax::lift<9><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,first);break;
                    case 13:parallax::lift<13><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,first);break;
                }else if(o.info.mode&1)switch(o.fine_patch){
                    case 5:lift<5,true><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,o.refine,first);break;
                    case 9:lift<9,true><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,o.refine,first);break;
                    case 13:lift<13,true><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,o.refine,first);break;
                }else switch(o.fine_patch){
                    case 5:lift<5><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,o.refine,first);break;
                    case 9:lift<9><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,o.refine,first);break;
                    case 13:lift<13><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,o.fine_lift,o.refine,first);break;
                }
            }else upsample<experimental><<<grid,block>>>(l,parents.p,previous.w,previous.h,a.p,first);
            for(int j=0;j<o.subpixel_passes;++j){
                propagate<experimental><<<grid,block>>>(l,a.p,b.p,j,(j+1<o.subpixel_passes&&j%2==0)?3:1,4.f,first);
                std::swap(a.p,b.p);
            }
            if(o.refine>0 && !o.fine_lift)refine<experimental><<<grid,block>>>(l,a.p,o.refine,first);
            if(o.polish){
                alignment::Params settings{o.polish_views?o.polish_views:l.budget,o.polish,
                    o.polish_radius,o.polish_range,o.polish_tilt,o.polish_bias,o.polish_geometry,
                    o.polish_trust,o.polish_prior,o.polish_delta};
                alignment::align_planes<<<grid,block>>>(l,previous,parents.p,a.p,first,settings);
            }
            if(o.micro_peers)encode_micro<<<grid,block>>>(l,a.p,micro,first);
            else if(o.peers)encode_peers<<<grid,block>>>(l,a.p,peers,first);
            else validate_launch(grid,block,previous,l,parents.p,a.p,d.z.p,first,fit);
            GPU(cudaGetLastError());
        }
        rec.stage("fine_match",t);
    }
    parents.clear();
    if(o.peers){
        d.init(s.w,s.h,s.n(),l.step);
        dim3 block(16,8),grid(ceildiv(l.w,16),ceildiv(l.h,8),s.n());
        if(o.fast_vote){
            int x=o.fast_vote==1?16:o.fast_vote==2?8:32;
            dim3 tile(x,(o.fast_vote==4?256:128)/x);
            dim3 launch(ceildiv(l.w,tile.x),ceildiv(l.h,tile.y),s.n());
            fit.pairing=o.pair_vote;fit.budget=o.vote_budget;
            if(fit.plan)validate_batch<2,true,true><<<launch,tile>>>(l,l,micro,micro,d.z.p,0,fit);
            else if(o.pair_vote)validate_batch<2,true><<<launch,tile>>>(l,l,micro,micro,d.z.p,0,fit);
            else validate_batch<4,true><<<launch,tile>>>(l,l,micro,micro,d.z.p,0,fit);
            rec.metric("vote_taps",o.pair_vote?2:4);rec.metric("vote_views",o.vote_budget?o.vote_budget:l.ncheck);
        }else if(o.micro_peers)validate_launch(grid,block,l,l,micro,micro,d.z.p,0,fit);
        else validate_launch(grid,block,l,l,peers,peers,d.z.p,0,fit);
        compact.clear();
        words.clear();
        rec.stage("peer_vote",t);
    }
    // Read-only surface fitting consumes packed values directly. Retain
    // the unpacked path for mutable filters, raster modes and diagnostics.
    if((o.gs=="surface"||(o.moments.enabled&&o.moments.packed)) && !o.complete && !o.smooth && !o.split_maps){
        d.packed=true;
        rec.metric("packed_depth",1.);
        return;
    }
    d.conf.resize(d.z.n);
    split_depths<<<(d.z.n+255)/256,256>>>(d.z.p,d.conf.p,int(d.z.n));
    rec.stage("fine_unpack",t);
}
