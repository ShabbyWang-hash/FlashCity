// The median-depth frustum graph is useful before the first pass. Thereafter
// re-rank neighbors by their observed agreement with a sparse set of probes.
// Diminishing returns for well-covered probes preserve less common views of
// facades, where repeatedly choosing almost coincident views adds little.
__global__ void rerank(Level l,const Plane* map,unsigned char* result,int mode,float angle,float diversity,float tol){
    constexpr int side=4,probes=side*side;
    __shared__ float evidence[probes][64],seen[probes],utility[64];
    __shared__ int ids[64];
    __shared__ V direction[64];
    int j=threadIdx.x,v=blockIdx.z;
    int tile=(v*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
    float rank=j<l.ncheck?1.f/(1.f+.032f*j):-1.f;
    if(j<probes)seen[j]=0.f;
    V dir{0,0,0};
    if(j<l.ncheck){
        Camera c=l.cams[v];
        Warp warp=l.warps[v*l.ncheck+j];
        Camera source=l.cams[warp.src];
        int left=blockIdx.x*l.tile,top=blockIdx.y*l.tile;
        int width=min(l.iw-left,l.tile),height=min(l.ih-top,l.tile);
        float depth_sum=0,ws=0;
        #pragma unroll 1
        for(int k=0;k<probes;++k){
            int x=min(l.w-1,(left+int((k%side+.5f)*width/side))/l.step);
            int y=min(l.h-1,(top+int((k/side+.5f)*height/side))/l.step);
            float u=(x+.5f)*l.step,t=(y+.5f)*l.step;
            Plane p=map[l.index(v,x,y)];
            if(p.score<.1f || !(p.r>l.rlow && p.r<l.rhigh))
                p={1.f/l.median[v],0,0,0};
            V h=warp.origin+warp.du*u+warp.dv*t+warp.baseline*p.r;
            float iz=1.f/h.z, a=h.x*iz,b=h.y*iz;
            float e=0;
            if(h.z>.3f&&a>2&&a<l.iw-2&&b>2&&b<l.ih-2){
                V q=c.world(u,t,1.f/p.r);
                V ray=(c.center-q).unit(),s=(source.center-q).unit();
                float parallax=ray.cross(s).norm();
                float gain=fminf(1.f,parallax/angle)*fminf(1.f,.44f/fmaxf(parallax,.001f));
                gain*=fminf(1.f,1.25f*fminf(iz,h.z));
                int sx=int(a/l.step),sy=int(b/l.step);
                Plane other=map[l.index(warp.src,sx,sy)];
                float r=other.at(a-(sx+.5f)*l.step,b-(sy+.5f)*l.step);
                float delta=(r*h.z/p.r-1.f)/tol;
                float trust=fminf(1.f,fmaxf(0.f,other.score));
                float support=trust/(1+delta*delta);
                if(mode>=3){
                    float sample=texel(v,u*l.scale,t*l.scale);
                    float projected=texel(warp.src,a*l.scale,b*l.scale);
                    float diff=(sample-projected)*20.f;
                    float photo=1.f/(1.f+diff*diff);
                    if(mode>=5){
                        // Ask where the epipolar displacement of each probe
                        // carries independent information about depth.
                        V dst=c.camera(source.center);
                        float dx=c.fx*dst.x+(c.cx-u)*dst.z,dy=c.fy*dst.y+(c.cy-t)*dst.z;
                        float sx=u*l.scale,sy=t*l.scale;
                        float gx=(texel(v,sx+.9f,sy)-texel(v,sx-.9f,sy))*255.f;
                        float gy=(texel(v,sx,sy+.9f)-texel(v,sx,sy-.9f))*255.f;
                        float grad=gx*dx+gy*dy;
                        float moment=(grad*grad/fmaxf(1.e-8f,dx*dx+dy*dy)+36.f)/(gx*gx+gy*gy+72.f);
                        float sine=parallax/angle;
                        if(mode!=7)gain*=fminf(1.3f,sine)*fminf(1.f,.53f/fmaxf(.01f,parallax));
                        if(mode!=6)gain*=.24f+1.52f*moment;
                        support=.67f*support+.33f*photo;
                    }else support=mode==3?.6f*support+.4f*photo:photo;
                }
                e=gain*(.2f+.8f*support);
                depth_sum+=e/p.r;
                ws+=e;
            }
            evidence[k][j]=e;
        }
        float z=ws>0?depth_sum/ws:l.median[v];
        dir=(source.center-c.world(left+.5f*width,top+.5f*height,z)).unit();
    }
    direction[j]=dir;
    __syncthreads();
    for(int step=0;step<l.nsrc;++step){
        float total=.001f;
        if(rank>=0) {
            #pragma unroll
            for(int k=0;k<probes;++k)
                total+=evidence[k][j]/(1.f+(mode>1?diversity:0.f)*seen[k]);
        }
        utility[j]=total*rank;ids[j]=j;
        __syncthreads();
        #pragma unroll
        for(int offset=32;offset;offset/=2){
            if(j<offset && utility[j+offset]>utility[j]) {
                utility[j]=utility[j+offset];ids[j]=ids[j+offset];
            }
            __syncthreads();
        }
        int selected=ids[0];
        if(!j)result[tile*l.nsrc+step]=selected;
        if(j<probes)seen[j]+=evidence[j][selected];
        if(j==selected)rank=-1;
        else if(rank>0)rank*=fminf(1.f,.22f+65.f*(dir-direction[selected]).norm2());
        __syncthreads();
    }
}
