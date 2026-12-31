// Local affine reproduction over a punctured 3x3x3 stencil. The intercept
// has an effective precision equal to its Schur complement. One-sided
// samples may predict a plausible gradient but give very little information
// about the missing value itself. Use the precision to limit propagation.
namespace reproduce {
struct LinearFit {
    V d{},dz{},s{},o{},rgb{};
    float w=0,z=0,zz=0;
    __device__ void add(V p,float a,float v,V color){
        V u=p*a;
        w+=a;d=d+u;dz=dz+u*v;
        s=s+V{u.x*p.x,u.y*p.y,u.z*p.z};
        o=o+V{u.x*p.y,u.x*p.z,u.y*p.z};
        rgb=rgb+color*a;
        float h=v*a;
        z+=h;zz+=h*v;
    }
    __device__ void solve(float reg,float& y,float& weight,V& slope,float& var){
        V a{s.x+reg,o.x,o.y},b{o.x,s.y+reg,o.z},c{o.y,o.z,s.z+reg};
        V ax=b.cross(c),ay=c.cross(a),az=a.cross(b);
        float r=1.f/fmaxf(1.e-10f,a.dot(ax));
        V x=V{d.dot(ax),d.dot(ay),d.dot(az)}*r;
        weight=fmaxf(.00001f,w-d.dot(x));
        y=(z-dz.dot(x))/weight;
        V rhs=dz-d*y;
        slope=V{rhs.dot(ax),rhs.dot(ay),rhs.dot(az)}*r;
        var=fmaxf(0.f,(zz-z*y-dz.dot(slope))/fmaxf(w,.001f));
    }
};
__global__ void update(Grid g,Cell* result,MomentOptions o,int step){
    int b=blockIdx.x,i=threadIdx.x,k=g.keys[b],at=b*BS+i;
    __shared__ Cell neighborhood[1000];
    int x=i&7,y=(i>>3)&7,z=i>>6;
    int j=harmonic::box(x,y,z);
    Cell c=g.cells[at];
    neighborhood[j]=c;
    // The two 10x10 faces and the 8 open rings in between contain 488 cells.
    if(i<488){
        int u,v,t;
        if(i<200){u=i%10;v=i/10%10;t=i/100*9;}
        else{
            int l=(i-200)%36;t=(i-200)/36+1;
            u=l<20?l%10:(l-20)/8*9;v=l<20?l/10*9:(l-20)%8+1;
        }
        int r=neighbour(g,k,b,u-1,v-1,t-1);
        neighborhood[(t*10+v)*10+u]=r<0?Cell{missing,make_uchar4(0,0,0,0)}:g.cells[r];
    }
    __syncthreads();
    bool observed=c.tsdf!=missing;
    if(!observed||o.repro_mix>0||o.repro_erode>0){
        LinearFit m;
        #pragma unroll
        for(int dz=-1;dz<=1;++dz){
            #pragma unroll
            for(int dy=-1;dy<=1;++dy){
                #pragma unroll
                for(int dx=-1;dx<=1;++dx){
                    if(!(dx||dy||dz))continue;
                    Cell a=neighborhood[j+dx+10*dy+100*dz];
                    int d2=dx*dx+dy*dy+dz*dz;
                    float f=d2==1?1.f:d2==2?.5f:.25f;
                    bool valid=a.tsdf!=missing;
                    float v=valid?a.tsdf/g.dx:0.f;
                    float strength=a.rgb.w?o.repro_base+(1.f-o.repro_base)*sat(a.rgb.w/32.f):o.repro_weak;
                    float w=valid?f*strength:0.f;
                    m.add(V{float(dx),float(dy),float(dz)},w,v,unpack(a.rgb));
                }
            }
        }
        if(m.w<.01f){if(o.repro_erode>0)c={missing,make_uchar4(0,0,0,0)};}
        else{
            float mean,w,var;V normal;
            m.solve(o.repro_ridge,mean,w,normal,var);
            if(observed){
                if(w<o.repro_erode)c={missing,make_uchar4(0,0,0,0)};
                else if(o.repro_mix>0){
                    float residual=mean-c.tsdf/g.dx;
                    float smooth=o.repro_mix*sat((w-.75f)*.3f);
                    float err=(sq(residual)+.35f*var)/sq(o.repro_limit);
                    if((step&1)&&o.repro_retain>0)smooth*=-o.repro_retain;
                    c.tsdf+=g.dx*residual*smooth/(1.f+err*err);
                }
            }else{
                float factor=1.f+sq(var/sq(o.repro_sigma));
                float upper=sat((2.72f-normal.norm2())/.64f);
                if(w*upper>=o.repro_min*factor&&fabsf(mean)<3.f){
                    c.tsdf=mean*g.dx;
                    c.rgb=pack(m.rgb*(1.f/m.w));c.rgb.w=0;
                }
            }
        }
    }
    result[at]=c;
}
void apply(Grid& g,Gpu<Cell>& cells,int n,MomentOptions o,Record& rec){
    Timer t;
    Gpu<Cell> next(cells.n);
    for(int j=0;j<o.reproduce;++j){
        update<<<n,BS>>>(g,next.p,o,j);
        std::swap(next.p,cells.p);g.cells=cells.p;
    }
    sync_gpu();rec.stage("local_continuation",t);
}
}
