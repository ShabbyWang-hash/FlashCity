// At each occupied cell compare the tentative plane with *other* rays.
// A nearer hit only occludes it. A confident ray through it is evidence
// against. The fit and vote are reduced in increasing camera order.
template<int N,bool photo=false,bool pixels=false,bool jets=false,bool pairs=false>
__global__ void check(Grid g,Maps m,const int* bases,const Sample* observations,Plane* planes,MomentOptions o,ushort4* selected=nullptr){
    __shared__ int list[N],prefix[N/32+1];
    const int b=blockIdx.x,id=threadIdx.x;
    const int from=bases[b],to=bases[b+1];
    if(from==to)return;
    int3 bc=g.coord(g.keys[b]);
    V mid=g.pos(bc,0)+V{4.f,4.f,4.f}*g.dx;
    for(int block=from;block<to;block+=N){
        int i=block+id;
        Plane f=i<to?planes[i]:Plane{};
        bool keep=i<to&&f.quality>.001f;
        V n=f.n;
        V p{};
        if(keep)p=g.pos(bc,f.origin&(BS-1))+(observations[i].p+n*f.delta+V{.5f,.5f,.5f})*g.dx;
        Picks rays{};
        float hits=0,free=0,near=0,mu=0,total=0,second=0,best=0;
        float face=0,w2=0;
        rayjet::Fit jet{};
        rayjet::Chart basis{};
        float original_delta=f.delta;
        if constexpr(jets)basis=rayjet::Chart::make(n);
        returns::Peak returning;
        parallax_pairs::Moments cross;
        V direction{};
        for(int c0=0;c0<m.n;c0+=N){
            int j=c0+id;
            bool use=j<m.n && overlaps(m.cams[j],mid,g.dx*8.5f,m);
            unsigned mask=__ballot_sync(0xffffffff,use);
            if(!(id&31))prefix[id>>5]=__popc(mask);
            __syncthreads();
            if(!id){
                int p=0;
                #pragma unroll
                for(int k=0;k<N/32;++k){int d=prefix[k];prefix[k]=p;p+=d;}
                prefix[N/32]=p;
            }
            __syncthreads();
            if(use)list[prefix[id>>5]+__popc(mask&((1u<<(id&31))-1u))]=j;
            __syncthreads();
            if(keep)for(int k=0;k<prefix[N/32];++k){
                int view=list[k];
                Camera c=m.cams[view];V q=c.project(p);
                if(q.z<m.zmin||q.z>m.zmax||q.x<0||q.x>=m.iw||q.y<0||q.y>=m.ih)continue;
                V look=c.center-p;
                float height=n.dot(look);
                float cosine=height*rsqrtf(look.norm2());
                if(cosine<.075f)continue;
                float tol=(1.22f+.4f*m.step*q.z/(g.dx*c.fx))*o.visibility_band;
                float w,err;
                if constexpr(pixels){
                    auto h=probe(g,m,o,c,view,look,n,height,q,cosine,tol);
                    free+=h.free;near+=h.near;w=h.score;err=h.offset;
                }else{
                    int x=int(q.x/m.step),y=int(q.y/m.step);
                    int t=(view*m.h+y)*m.w+x;
                    float z=m.z[t];
                    if(z<m.zmin||z>m.zmax)continue;
                    float a=-c.ray((x+.5f)*m.step,(y+.5f)*m.step).dot(n);
                    float weight=(.15f+.85f*cosine)*sat(m.conf[t]*.66f);
                    err=(height-z*a)/g.dx;
                    if(o.returns)returning.observe(err,o.return_radius,weight);
                    if constexpr(jets)if(fabsf(err)<1.6f*tol)
                        jet.measure(basis,n,look,1.f/g.dx,c,view,m,x,y,z,weight,cosine,o);
                    float e=err/tol;
                    if(e<-1.f)free+=weight*sat(-e-1.f);
                    if(e>1.f)near+=weight*sat(e-1.f);
                    w=fabsf(e)<1.6f?weight/(1.f+2.5f*e*e):0.f;
                }
                if(w>0){
                    if constexpr(photo){
                        rays.insert(view,w*(.35f+.65f*cosine),look*rsqrtf(look.norm2()),n,observations[i],o.light_groups);
                    }
                    hits+=w;
                    if constexpr(pairs)cross.add(look*rsqrtf(look.norm2()),w,err);
                    direction=direction+look*(w*rsqrtf(look.norm2()));
                    face=fmaxf(face,cosine*sat(2.f*w));
                    w2+=w*w;
                    second=fmaxf(second,fminf(w,best));best=fmaxf(w,best);
                    // Bounded influence. Measure the ray on the local plane,
                    // not on a fronto-parallel depth layer.
                    float wr=w/(1.f+sq(err/(.2f+o.band)));
                    total+=wr;
                    mu+=wr*err;
                }
            }
            __syncthreads();
        }
        if constexpr(photo)if(i<to){
            selected[i]=make_ushort4(rays.id[0],rays.id[1],rays.id[2],rays.id[3]);
        }
        if(keep){
            float relaxation=1.f;
            float raw_space=free;
            if(o.layers){
                float r=layers::fraction(f.residual,f.cover,o.layer_scale);
                float count=hits*hits/(w2+.0001f);
                float span=sqrtf(fmaxf(0.f,hits*hits-direction.norm2())/fmaxf(.00001f,hits*hits-w2));
                auto s=layers::inspect(r,count,span,hits,near,free,o);
                free*=s.penalty;
                f.quality*=s.weight;
                relaxation+=r*(o.layer_shift-1.f);
                if(s.blend>0){
                    V a=(n*(1.f-s.blend)+direction.unit()*s.blend).unit();
                    f.delta*=a.dot(n);f.n=a;
                }
            }
            float peak=0.f;
            if(o.returns){
                peak=returning.update(raw_space,direction,hits,w2,face,o);
                free*=1.f-o.return_release*peak;
            }
            float visibility=(hits+.25f)/(hits+.25f+o.visible*free+o.guard);
            if constexpr(pairs){
                parallax_pairs::fuse(f,cross.estimate(hits,direction),visibility,face,relaxation,o);
            }else{
                float localization=o.edge*mu/(.25f+total);
                f.delta+=fmaxf(-.6f,fminf(.6f,localization*relaxation));
                f.quality*=__powf(visibility,2.f*o.tighten);
                float vis=1.f;
                if(o.facing>0)vis*=sat(face/o.facing);
                if(o.votes>0)vis*=sat((hits*hits/(w2+.0001f)-.95f)/o.votes);
                if(o.diversity>0){
                    float scatter=sqrtf(fmaxf(0.f,hits*hits-direction.norm2())/fmaxf(.00001f,hits*hits-w2));
                    vis*=sat(scatter/o.diversity);
                }
                if(o.clean>0)vis/=1.f+o.clean*f.residual/(.025f+f.cover);
                f.quality*=vis*vis;
                if(o.mode&1)f.quality*=sat(.1f+second*2.35f);
                if(o.mode&2)f.quality*=sat((hits+.75f)/(1.f+.22f*near));
                if(o.mode&4)f.quality*=sat((hits+.25f)/(1.f+hits*.15f));
                if(o.returns){
                    float agreement=peak*peak;
                    f.quality*=1.f-o.return_cut*(1.f-peak);
                    f.quality=fmaxf(f.quality,o.strength*o.return_gain*agreement);
                    f.delta*=1.f-o.return_shift*agreement;
                }
                if(o.witness)witness::correct(observations[i],f,hits,raw_space,o);
                if constexpr(jets)jet.update(f,basis,n,original_delta,hits*hits/(w2+.0001f),o);
            }
            planes[i]=f;
        }
    }
}
