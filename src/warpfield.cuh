namespace filmwarp {
__device__ inline void cubic(float x,float* k){
    float y=1.f-x;
    k[0]=-.5f*x*y*y;k[1]=1.f-x*x*(2.5f-1.5f*x);
    k[2]=1.f-y*y*(2.5f-1.5f*y);k[3]=-.5f*y*x*x;
}
__global__ void apply(const Film* fields,const unsigned char* input,unsigned char* output,
                      int w,int h,float gain,float limit){
    int a=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(a>=w||b>=h)return;
    float x=(a+.5f)*(2.f/w)-1,y=(b+.5f)*(2.f/h)-1;
    float z[10]={1,x,y,x*y,x*x-.25f,y*y-.25f,x*x*x,y*y*y,x*x*y,x*y*y};
    float dx=0,dy=0;
    #pragma unroll
    for(int i=0;i<10;++i){
        dx+=z[i]*fields[v].x[i];dy+=z[i]*fields[v].y[i];
    }
    float g=gain*fminf(1.f,limit*rsqrtf(1.e-10f+dx*dx+dy*dy));
    dx*=g;dy*=g;
    int startx=__float2int_rd(dx),starty=__float2int_rd(dy);
    float wx[4],wy[4];
    cubic(dx-startx,wx);cubic(dy-starty,wy);
    V c{};
    #pragma unroll
    for(int j=0;j<4;++j){
        int t=(v*h+max(0,min(h-1,b+starty+j-1)))*w;
        #pragma unroll
        for(int i=0;i<4;++i){
            int id=t+max(0,min(w-1,a+startx+i-1));
            auto rgb=input+3ull*id;
            c=c+V{float(rgb[0]),float(rgb[1]),float(rgb[2])}*(wx[i]*wy[j]);
        }
    }
    auto dst=output+3ull*((v*h+b)*w+a);
    dst[0]=__float2int_rn(fminf(255.f,fmaxf(0.f,c.x)));
    dst[1]=__float2int_rn(fminf(255.f,fmaxf(0.f,c.y)));
    dst[2]=__float2int_rn(fminf(255.f,fmaxf(0.f,c.z)));
}
void run(const Scene& s,const Options& o,Data& data,Record& rec){
    Timer t;
    Gpu<Film> fields(s.films);
    Gpu<unsigned char> output(data.rgb.n);
    apply<<<dim3(ceildiv(s.w,32),ceildiv(s.h,8),s.n()),dim3(32,8)>>>(
        fields.p,data.rgb.p,output.p,s.w,s.h,o.film_weight,o.film_limit);
    sync_gpu();
    std::swap(data.rgb.p,output.p);
    rec.metric("sensor_track_pairs",s.film_count);
    rec.metric(o.keypatch.passes?"sensor_fit_in_patch_s":"sensor_fit_in_load_s",s.film_time);
    rec.stage("sensor_resample",t);
}
}
