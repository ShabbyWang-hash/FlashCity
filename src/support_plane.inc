namespace pavement {
struct Votes {unsigned visible,beyond,color;};
__global__ void gather(Frame frame,Maps m,Votes* table,float cosine,Options2D o){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=m.w||y>=m.h)return;
    int p=(v*m.h+y)*m.w+x;
    float z=m.z[p],weight=m.conf?m.conf[p]:1.f;
    if(!(z>m.zmin&&z<m.zmax&&weight>=o.hit))return;
    Camera c=m.cams[v];
    float u=(x+.5f)*m.step,t=(y+.5f)*m.step;
    int id=-1;
    int flag=frame.classify(c.center,c.ray(u,t),z,m.zmin,m.zmax,cosine,o,id);
    if(!flag)return;
    unsigned bit=1u<<((unsigned(v)*2654435761u)>>27);
    if(flag<0){
        atomicOr(&table[id].beyond,bit);
        return;
    }
    int a=min(m.cw-1,int(u)/m.color_step),b=min(m.ch-1,int(t)/m.color_step);
    const unsigned char* rgb=m.rgb+3ull*((v*m.ch+b)*m.cw+a);
    unsigned color=(unsigned(max(1,int(byte(weight*53.f))))<<24)|
             (unsigned(rgb[2])<<16)|(unsigned(rgb[1])<<8)|unsigned(rgb[0]);
    atomicOr(&table[id].visible,bit);atomicMax(&table[id].color,color);
}
__global__ void cover(Frame frame,const Votes* evidence,unsigned* layer,Options2D o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=frame.width*frame.height2)return;
    int x=i%frame.width,y=i/frame.width;
    unsigned supported=0,against=0,nearby=0,tone=0;
    int best=1000000,sides=0;
    int r=o.radius,mid=r*r;
    for(int ty=-r;ty<=r;ty++)for(int tx=-r;tx<=r;tx++){
        int d2=tx*tx+ty*ty;
        if(d2>mid||unsigned(x+tx)>=frame.width||unsigned(y+ty)>=frame.height2)continue;
        Votes s=evidence[i+tx+ty*frame.width];
        if(d2<=2)against|=s.beyond;
        if(!s.visible)continue;
        supported|=s.visible;
        if(d2<=2)nearby|=s.visible;
        sides|=(tx<0)|((tx>0)<<1)|((ty<0)<<2)|((ty>0)<<3);
        if(d2<best){tone=s.color;best=d2;}
    }
    bool span=(sides&3)==3||(sides&12)==12;
    bool ok=trust(__popc(supported),__popc(against),__popc(nearby),span,o);
    layer[i]=ok?tone:0u;
}
__global__ void merge(Grid g,Frame frame,const unsigned* layer,Options2D o){
    int b=blockIdx.x,j=threadIdx.x;
    int3 brick=g.coord(g.keys[b]);
    V pos=g.pos(brick,j);
    float h=frame.elevation(pos)-o.shift*g.dx;
    if(fabsf(h)>g.dx*o.clip)return;
    int at=frame.index(pos-frame.up*h);
    if(at<0)return;
    unsigned q=layer[at];
    if(!q)return;
    Cell& out=g.cells[b*BS+j];
    if(out.tsdf==missing){
        out.tsdf=h;
        out.rgb=make_uchar4(q&255u,(q>>8)&255u,(q>>16)&255u,0);
    }else{
        out.tsdf=join(out.tsdf,h,o.join);
    }
}
Frame build(Grid g,Maps m,Depth& d,const Options& opt,Gpu<unsigned>& layer,Record& rec,Timer& t){
    V u=d.vertical;
    require(fabsf(u.norm2()-1.f)<.001f,"No valid support plane");
    Options2D rule{opt.pavement,opt.pavement_views,opt.pavement_join,opt.pavement_band,opt.pavement_hit,
        opt.pavement_through,opt.pavement_shift,opt.pavement_clip};
    int z=axis(u);
    Frame f{u,d.floor,g.dx,8*(z==0?g.y0:g.x0),8*(z==2?g.y0:g.z0),8*(z==0?g.ny:g.nx),8*(z==2?g.ny:g.nz),z};
    size_t total=size_t(f.width)*f.height2;
    require(total>0&&total<=120000000,"Support plane too large");
    Gpu<Votes> votes(total);votes.zero();
    gather<<<dim3(ceildiv(m.w,32),ceildiv(m.h,8),m.n),dim3(32,8)>>>(f,m,votes.p,opt.ground_cos,rule);
    layer.resize(total);
    cover<<<ceildiv(int(total),256),256>>>(f,votes.p,layer.p,rule);
    sync_gpu();
    rec.metric("pavement_sites",total);
    rec.stage("pavement_support",t);
    return f;
}
}
