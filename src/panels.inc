// A sparse collection of tangent charts. Only measured, mutually compatible
// surfels vote for a chart. The proposal at an empty cell must be supported
// from more than one direction and survive independent free-space checks.
namespace panels {
using layout::Witness;
using layout::Patch;
__constant__ Patch chart[layout::maximum];
struct Bin {int w,h,r,g,b;};
struct Node {float weight,h;uchar4 rgb;};
__device__ inline Witness site(Grid g,Sample s,Plane f){
    V p=g.pos(g.coord(g.keys[f.origin/BS]),f.origin&511)*(1.f/g.dx)+V{.5f,.5f,.5f};
    p=p+s.p+f.n*f.delta;
    return {p,sat(f.quality),f.n,0};
}
__global__ void gather(Grid g,const Sample* s,const Plane* p,int n,int count,Witness* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int j=int((int64_t(i)*n+n/2)/count);
    out[i]=site(g,s[j],p[j]);
}
__global__ void assign(Grid g,const Sample* s,const Plane* p,int n,int size,Bin* bins,float width){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||!(p[i].quality>.01f))return;
    Witness t=site(g,s[i],p[i]);
    int best=-1;float top=.01f,d=0;
    #pragma unroll 1
    for(int j=0;j<size;++j){
        Patch f=chart[j];
        float e=f.n.dot(t.p)-f.d,angle=f.n.dot(t.n);
        if(fabsf(e)>width*2.25f||angle<.6f)continue;
        float w=sq((angle-.6f)*2.5f)/(1.f+sq(sq(e/(1.35f*width))));
        if(w<=top)continue;
        int x=rnd(t.p.dot(f.a)/f.step-f.left),y=rnd(t.p.dot(f.b)/f.step-f.top);
        if(x<0||y<0||x>=f.cols||y>=f.rows)continue;
        top=w;best=f.first+y*f.cols+x;d=e;
    }
    if(best<0)return;
    int w=rnd(t.weight*top*64.f);
    if(!w)return;
    auto q=s[i].rgb;
    Bin& a=bins[best];
    atomicAdd(&a.w,w);atomicAdd(&a.h,rnd(w*64.f*d));
    atomicAdd(&a.r,w*q.x);atomicAdd(&a.g,w*q.y);atomicAdd(&a.b,w*q.z);
}
__global__ void collapse(const Bin* bins,Node* values,int n,float mass){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Bin a=bins[i];
    float r=1.f/max(1,a.w);
    values[i]={sat(a.w/(64.f*mass)),a.h*(r/64.f),pack(V{float(a.r),float(a.g),float(a.b)}*r)};
}
__device__ inline V at(Patch f,int x,int y,float h){
    return f.n*(f.d+h)+f.a*((x+f.left)*f.step)+f.b*((y+f.top)*f.step);
}
__constant__ int2 spokes[8]={{2,0},{2,1},{2,2},{1,2},{0,2},{-1,2},{-2,2},{-2,1}};
// A gap bracketed by two measurements is safer than the same gap at a
// silhouette. Track directional support separately from measured density.
__global__ void propose(const Node* values,Node* dest,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Patch f=chart[blockIdx.y];
    if(i>=f.rows*f.cols)return;
    int x=i%f.cols,y=i/f.cols; i+=f.first;
    Node c=values[i];
    float mass=c.weight*4.f,offset=mass*c.h;
    V rgb=unpack(c.rgb)*mass;
    float coverage=0,paired=0;
    #pragma unroll 1
    for(int j=0;j<8;++j){
        int2 dir=spokes[j];
        float arm[2]={};
        #pragma unroll
        for(int side=0;side<2;++side){
            int sign=side?-1:1;
            for(int h=1;h<=o.panel_gap;++h){
                int xx=x+sign*((dir.x*h+1)>>1),yy=y+sign*((dir.y*h+1)>>1);
                if(xx<0||yy<0||xx>=f.cols||yy>=f.rows)break;
                Node other=values[f.first+yy*f.cols+xx];
                float w=other.weight*(1.f-.72f*(h-1.f)/o.panel_gap);
                if(w<=arm[side])continue;
                float m=(w-arm[side])/h;
                arm[side]=w;
                mass+=m;offset+=m*other.h;
                rgb=rgb+unpack(other.rgb)*m;
                if(w>.68f)break;
            }
        }
        coverage+=arm[0]+arm[1];
        paired+=fminf(arm[0],arm[1]);
    }
    coverage*=1.f/16.f;paired*=1.f/8.f;
    float score=.48f*coverage+.52f*paired;
    if(o.panel_mode&4)score=.91f*coverage+.09f*paired;
    score=fmaxf(c.weight*.66f+.34f*coverage,score);
    float k=1.f/fmaxf(mass,1.e-6f);
    dest[i]={score,o.panel_relax*offset*k,pack(rgb*k)};
}
#include "reflectance.inc"
#include "reach.inc"
template<bool photo>
__global__ void verify(Grid g,Maps m,Node* values,Barrier* edge,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Patch f=chart[blockIdx.y];
    if(i>=f.rows*f.cols)return;
    int x=i%f.cols,y=i/f.cols; i+=f.first;
    Node c=values[i];
    if(!photo&&c.weight<o.panel_core*.4f){values[i].weight=0;return;}
    patch_support::Summary texture{};
    Light light{};
    V u=at(f,x,y,c.h),p=u*g.dx;
    float clear=0,hits=0,sight=0;
    if(photo||o.panel_sight>0||o.panel_guard>0){
        #pragma unroll 1
        for(int j=0;j<m.n;++j){
            Camera cam=m.cams[j];
            V q=cam.project(p);
            if(q.z<m.zmin||q.z>m.zmax||q.x<0||q.y<0||q.x>=m.iw||q.y>=m.ih)continue;
            V eye=cam.center-p;
            float cos=f.n.dot(eye)*rsqrtf(eye.norm2());
            if(cos<.12f)continue;
            int zidx=(j*m.h+min(m.h-1,int(q.y/m.step)))*m.w+min(m.w-1,int(q.x/m.step));
            float z=m.z[zidx];
            if(z>m.zmin&&z<m.zmax){
                float sd=(z-q.z)*cos/g.dx;
                if(sd<-o.panel_depth)continue; // occluded
                float w=cos*sat(m.conf[zidx]*.85f);
                clear+=w*sat(sd-o.panel_depth);
                hits+=w/(1.f+sq(sd/o.panel_sigma));
            }
            if constexpr(photo){
                light.add(m,j,q,eye,cos);
                if(o.chart_radius>0){
                    float h=g.dx*o.chart_radius;
                    radiometry::Photo film{m.rgb,m.cw,m.ch,m.color_step};
                    texture.sample(film,j,cam,p,f.a*h,f.b*h,cos*cos,o.chart_noise);
                }
            }
            sight+=cos;
        }
        c.weight/=1.f+sq(clear*o.panel_guard/(1.f+hits));
        if(o.panel_sight>0)c.weight*=sat(sight/o.panel_sight);
    }
    if constexpr(photo){
        V color{};
        float angular=0.f;
        float e=trust(light,o,color,angular);
        if(o.chart_radius>0)e=texture.likelihood(e,angular,o);
        float allow=1.f/(1.f+sq(clear*o.panel_guard/(1.f+hits)));
        if(o.panel_sight>0)allow*=sat(sight/o.panel_sight);
        edge[i]={allow,e,pack(color)};
        float measured=sat(hits*.38f)*sat(c.weight);
        float check=fmaxf(measured,e);
        float growth=sat(3.f*c.weight);
        c.weight=sat(c.weight*(1.f-o.paint_care*(1.f-check))+o.paint_expand*e*allow*growth);
        if(o.chart_radius>0){
            float real=sat(hits*.38f);
            // A genuine measured root remains available irrespective of
            // albedo. A new surface needs stronger inter-view agreement.
            float gain=fmaxf(real,__powf(sat(e),o.chart_exponent));
            c.weight*=1.f-o.chart_confirm*(1.f-gain);
        }
        float k=.86f*e;
        c.rgb=pack(unpack(c.rgb)*(1.f-k)+color*k);
    }
    values[i]=c;
}
__global__ void mark(Grid g,const Node* values,unsigned* mask,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Patch f=chart[blockIdx.y];
    if(i>=f.rows*f.cols)return;
    int x=i%f.cols,y=i/f.cols;i+=f.first;
    Node c=values[i];
    if(c.weight<o.panel_core)return;
    V u=at(f,x,y,c.h);
    float radius=f.step*1.5f+2.5f;
    int x0=max(1,(__float2int_rd(u.x-radius)>>3)-g.x0);
    int y0=max(1,(__float2int_rd(u.y-radius)>>3)-g.y0);
    int z0=max(1,(__float2int_rd(u.z-radius)>>3)-g.z0);
    int x1=min(g.nx-2,(__float2int_rd(u.x+radius)>>3)-g.x0);
    int y1=min(g.ny-2,(__float2int_rd(u.y+radius)>>3)-g.y0);
    int z1=min(g.nz-2,(__float2int_rd(u.z+radius)>>3)-g.z0);
    float margin=4.f*(fabsf(f.n.x)+fabsf(f.n.y)+fabsf(f.n.z))+2.55f+1.5f*o.panel_relax*o.panel_sigma;
    for(int bz=z0;bz<=z1;++bz)for(int by=y0;by<=y1;++by)for(int bx=x0;bx<=x1;++bx){
        V center=V{(bx+g.x0)*8.f+4.f,(by+g.y0)*8.f+4.f,(bz+g.z0)*8.f+4.f};
        if(fabsf(f.n.dot(center)-f.d)<=margin)atomicOr(mask+g.key(bx,by,bz),1u<<blockIdx.y);
    }
}
__global__ void extend(Grid g,const unsigned* mask,int* active,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)active[i]=int(g.index[i]>=0||mask[i]!=0);
}
__global__ void blend(Grid g,Grid next,const unsigned* mask,const Node* values,MomentOptions o){
    int b=blockIdx.x,l=threadIdx.x,k=next.keys[b],parent=g.index[k];
    Cell c{missing,make_uchar4(0,0,0,0)};
    if(parent>=0)c=g.cells[parent*BS+l];
    unsigned bits=mask[k];
    if(bits&&((c.tsdf==missing)?(o.panel_mode&1):(o.panel_mode&2))){
        V p=g.pos(g.coord(k),l)*(1.f/g.dx);
        float best=0,dist=0,reliability=0;
        V rgb{};
        while(bits){
            int id=__ffs(bits)-1;bits&=bits-1;
            Patch f=chart[id];
            float d=p.dot(f.n)-f.d;
            if(fabsf(d)>2.4f+2.25f*o.panel_sigma*o.panel_relax)continue;
            float u=p.dot(f.a)/f.step-f.left,v=p.dot(f.b)/f.step-f.top;
            int x=__float2int_rd(u),y=__float2int_rd(v);
            if(x<0||y<0||x+1>=f.cols||y+1>=f.rows)continue;
            u-=x;v-=y;
            float w=0,h=0;
            V color{};
            #pragma unroll
            for(int j=0;j<4;++j){
                Node q=values[f.first+(y+(j>>1))*f.cols+x+(j&1)];
                float m=q.weight*((j&1)?u:1-u)*((j&2)?v:1-v);
                w+=m;h+=m*q.h;color=color+unpack(q.rgb)*m;
            }
            if(w<o.panel_core)continue;
            d-=h/w;
            if(fabsf(d)>2.25f)continue;
            float score=w/(1.f+.23f*d*d);
            if(score>best){best=score;dist=d;reliability=w;rgb=color*(1.f/w);}
        }
        if(best>0){
            if(c.tsdf==missing){
                c.tsdf=dist*g.dx;c.rgb=pack(rgb);c.rgb.w=0;
            }else{
                float e=dist-c.tsdf/g.dx;
                float factor=o.panel_blend*sat(reliability*1.45f)/(1.f+sq(sq(e/o.panel_limit)));
                c.tsdf+=g.dx*e*factor;
            }
        }
    }
    next.cells[b*BS+l]=c;
}
void apply(Grid& g,Maps m,int& blocks,Gpu<int>& index,Gpu<int>& keys,Gpu<Cell>& cells,int n,
           Gpu<Sample>& samples,Gpu<Plane>& planes,MomentOptions o,Record& rec,Timer& t){
    int count=std::min(o.panel_budget,n);
    vector<Witness> host(count);
    {
        Gpu<Witness> w(count);
        gather<<<ceildiv(count,128),128>>>(g,samples.p,planes.p,n,count,w.p);
        w.download(host.data());
    }
    auto fit=layout::find(host,o);
    int size=int(fit.patches.size());
    rec.metric("dominant_planes",size);rec.metric("dominant_mass",fit.total);
    rec.metric("panel_area_cells",fit.cells);rec.stage("layout_estimation",t);
    if(!size)return;
    GPU(cudaMemcpyToSymbol(chart,fit.patches.data(),size*sizeof(Patch)));
    if(o.reach_steps){
        transport::screen(g,m,fit,o,rec);
        rec.stage("layout_test",t);
        size=fit.patches.size();
        if(!size)return;
        GPU(cudaMemcpyToSymbol(chart,fit.patches.data(),size*sizeof(Patch)));
    }
    int largest=0;
    for(auto& f:fit.patches)largest=std::max(largest,f.cols*f.rows);
    dim3 launch(ceildiv(largest,128),size);
    Gpu<Node> data(fit.cells);
    {
        Gpu<Bin> bins(fit.cells);bins.zero();
        assign<<<ceildiv(n,128),128>>>(g,samples.p,planes.p,n,size,bins.p,o.panel_sigma);
        samples.clear();planes.clear();
        Gpu<Node> support(fit.cells);
        collapse<<<ceildiv(fit.cells,128),128>>>(bins.p,support.p,fit.cells,o.panel_mass);
        if(o.reach_steps)transport::propagate(g,m,launch,o,support,data);
        else propose<<<launch,128>>>(support.p,data.p,o);
    }
    rec.stage("layout_support",t);
    Gpu<unsigned> mask(g.count());mask.zero();
    if(o.paint){
        Gpu<Barrier> barrier(fit.cells);
        Gpu<Node> other(fit.cells);
        verify<true><<<launch,128>>>(g,m,data.p,barrier.p,o);
        for(int step=1;step<o.paint;++step){
            carry<<<launch,128>>>(data.p,other.p,barrier.p,o);
            std::swap(data.p,other.p);
        }
    }else if(!o.reach_steps)verify<false><<<launch,128>>>(g,m,data.p,nullptr,o);
    mark<<<launch,128>>>(g,data.p,mask.p,o);
    rec.stage("layout_visibility",t);
    if(o.panel_mode&1){
        Grid next=g;
        Gpu<int> active(g.count()+1),newkeys;active.zero();next.index=active.p;
        extend<<<ceildiv(g.count(),256),256>>>(g,mask.p,active.p,g.count());
        int nb=compact_blocks(next,active,newkeys);
        Gpu<Cell> result(size_t(nb)*BS);next.cells=result.p;
        blend<<<nb,BS>>>(g,next,mask.p,data.p,o);
        caps::replace(index,active);caps::replace(keys,newkeys);caps::replace(cells,result);
        g=next;blocks=nb;
    }else blend<<<blocks,BS>>>(g,g,mask.p,data.p,o);
    sync_gpu();rec.metric("panel_blocks",blocks);rec.stage("layout_fusion",t);
}
}
