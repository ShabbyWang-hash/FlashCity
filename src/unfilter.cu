#include "device.cuh"
namespace {
__device__ unsigned char unfilter(int f,int e,int a,int b,int c){
    // PNG predictor. Addition wraps independently in each color channel.
    int x=abs(b-c),y=abs(a-c),z=abs(a+b-2*c);
    int paeth=(x<=y&&x<=z)?a:(y<=z?b:c);
    int d=f==0?0:f==1?a:f==2?b:f==3?(a+b)/2:paeth;
    return static_cast<unsigned char>(e+d);
}
// Parallelize dependencies across anti-diagonals. Only the two preceding
// diagonals are needed as input. Warp lanes advance independent image rows.
template<bool compact,bool color_only=false>
__global__ void rgba(const unsigned char* src,unsigned char* dst,int w,int h,int* bad,size_t pitch=0){
    src+=pitch*blockIdx.x;
    if(compact)dst+=size_t(blockIdx.x)*3*((w+1)/2)*((h+1)/2);
    else dst+=size_t(blockIdx.x)*3*w*h;
    extern __shared__ uchar4 scratch[];
    int stride=4*w+1;
    uchar4 *a=scratch,*b=a+h,*c=b+h;
    unsigned err=0;
    for(int d=0;d<w+h-1;++d) {
        for(int y=threadIdx.x;y<h;y+=blockDim.x) {
            int x=d-y;
            if(x<0||x>=w)continue;
            uchar4 left=x?b[y]:uchar4{};
            uchar4 up=y?b[y-1]:uchar4{};
            uchar4 ul=(x&&y)?a[y-1]:uchar4{};
            int f=src[y*stride];
            const unsigned char* q=src+stride*y+1+4*x;
            uchar4 val=make_uchar4(unfilter(f,q[0],left.x,up.x,ul.x),unfilter(f,q[1],left.y,up.y,ul.y),
                                   unfilter(f,q[2],left.z,up.z,ul.z),unfilter(f,q[3],left.w,up.w,ul.w));
            err|=(!color_only && val.w!=255) || f>4;
            c[y]=val;
            if(compact){
                // A finished odd/odd texel completes exactly one 2x2 footprint.
                // Duplicate the final row or column when dimensions are odd.
                if(((x&1)||x==w-1) && ((y&1)||y==h-1)){
                    if(!(x&1)){left=val;ul=up;}
                    if(!(y&1)){up=val;ul=left;}
                    auto out=dst+3*((y/2)*((w+1)/2)+(x/2));
                    out[0]=(val.x+left.x+up.x+ul.x+2)/4;
                    out[1]=(val.y+left.y+up.y+ul.y+2)/4;
                    out[2]=(val.z+left.z+up.z+ul.z+2)/4;
                }
            }else{
                auto out=dst+3*(y*w+x);
                out[0]=val.x;out[1]=val.y;out[2]=val.z;
            }
        }
        __syncthreads();
        auto temp=a;a=b;b=c;c=temp;
    }
    if(err)atomicExch(bad,1);
}
}
void batched_rgb(const unsigned char* src,unsigned char* dest,size_t pitch,int w,int h,int count,int* bad,cudaStream_t st){
    rgba<false,true><<<count,512,3*sizeof(uchar4)*h,st>>>(src,dest,w,h,bad,pitch);
    GPU(cudaGetLastError());
}
void batched_unfilter(const unsigned char* src,unsigned char* dest,size_t pitch,int w,int h,int count,int* bad,cudaStream_t st){
    rgba<true><<<count,512,3*sizeof(uchar4)*h,st>>>(src,dest,w,h,bad,pitch);
    GPU(cudaGetLastError());
}
void unfilter_png(const unsigned char* src,unsigned char* dst,int w,int h,int* bad,cudaStream_t stream,bool compact){
    if(compact)rgba<true><<<1,512,3*sizeof(uchar4)*h,stream>>>(src,dst,w,h,bad);
    else rgba<false><<<1,512,3*sizeof(uchar4)*h,stream>>>(src,dst,w,h,bad);
    GPU(cudaGetLastError());
}

namespace {
__device__ unsigned char saturate(int x) {return static_cast<unsigned char>(min(255,max(0,x)));}
// JPEG full-range YCbCr. Use one chroma pair for each 2x2 footprint, with
// integer coefficients rounded at 16 fractional bits as in libjpeg.
__global__ void yuv420(const unsigned char* src,unsigned char* dst,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int cw=(w+1)/2,ch=(h+1)/2;
    int lum=src[2*cw*y+x];
    int uv=4*cw*ch+(y/2)*cw+x/2;
    int cb=src[uv]-128,cr=src[uv+cw*ch]-128;
    auto out=dst+3*(y*w+x);
    out[0]=saturate(lum+((91881*cr+32768)>>16));
    out[1]=saturate(lum+((-22554*cb-46802*cr+32768)>>16));
    out[2]=saturate(lum+((116130*cb+32768)>>16));
}
}
void yuv420_to_rgb(const unsigned char* src,unsigned char* dst,int w,int h,cudaStream_t stream){
    yuv420<<<dim3(ceildiv(w,32),ceildiv(h,8)),dim3(32,8),0,stream>>>(src,dst,w,h);
    GPU(cudaGetLastError());
}

namespace {
// Integrate source texel boxes over each output pixel. Luma and RGB use
// identical footprints including non-integer downscaling and clipped tails.
template<int channels>
__global__ void area_pixels(const unsigned char* src,unsigned char* dst,int sw,int sh,int w,int h,float dx,float dy){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    float left=x*dx,right=(x+1)*dx,top=y*dy,bottom=(y+1)*dy;
    float sum[channels]={},area=0;
    for(int j=int(top);j<bottom && j<sh;++j){
        float wy=fminf(bottom,j+1.f)-fmaxf(top,float(j));
        for(int i=int(left);i<right && i<sw;++i){
            float weight=wy*(fminf(right,i+1.f)-fmaxf(left,float(i)));
            #pragma unroll
            for(int c=0;c<channels;++c)sum[c]+=weight*src[(j*sw+i)*channels+c];
            area+=weight;
        }
    }
    #pragma unroll
    for(int c=0;c<channels;++c)dst[(y*w+x)*channels+c]=saturate(__float2int_rn(sum[c]/area));
}
}
void area_resize(const unsigned char* src,unsigned char* dst,int sw,int sh,int w,int h,
                 float dx,float dy,int channels,cudaStream_t stream){
    dim3 grid(ceildiv(w,32),ceildiv(h,8)),block(32,8);
    if(channels==1)area_pixels<1><<<grid,block,0,stream>>>(src,dst,sw,sh,w,h,dx,dy);
    else area_pixels<3><<<grid,block,0,stream>>>(src,dst,sw,sh,w,h,dx,dy);
    GPU(cudaGetLastError());
}

// Spatially reduce a single full image on its upload stream. The bank holds
// measured colors at stride two, not precomputed descriptors or depths.
namespace {
__global__ void shrink(const unsigned char* src,unsigned char* dst,int w,int h,int channels){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x*2>=w||y*2>=h)return;
    for(int c=0;c<channels;++c) {
        int sum=0;
        #pragma unroll
        for(int j=0;j<2;++j)for(int k=0;k<2;++k)
            sum+=src[(min(y*2+j,h-1)*w+min(x*2+k,w-1))*channels+c];
        dst[(y*((w+1)/2)+x)*channels+c]=(sum+2)/4;
    }
}
}
void shrink_rgb(const unsigned char* src,unsigned char* dst,int w,int h,int channels,cudaStream_t stream){
    shrink<<<dim3(ceildiv(w,64),ceildiv(h,16)),dim3(32,8),0,stream>>>(src,dst,w,h,channels);
    GPU(cudaGetLastError());
}


// PNG Sub is a scan along each row. Pack three independent modulo-256
// sums into one integer, leaving two guard bits between adjacent colors.
// Alpha is never loaded into the predictor or the image bank.
namespace {
constexpr unsigned rgb_mask=0x0ff3fcffu;
__device__ __forceinline__ unsigned add_rgb(unsigned a,unsigned b){return (a+b)&rgb_mask;}
__device__ __forceinline__ unsigned warp_prefix_rgb(unsigned v){
    #pragma unroll
    for(int d=1;d<32;d*=2){
        unsigned prev=__shfl_up_sync(0xffffffff,v,d);
        if((threadIdx.x&31)>=d)v=add_rgb(v,prev);
    }
    return v;
}
__global__ void sub_unpredict(const unsigned char* src,unsigned char* dst,size_t pitch,int w,int h,int* bad){
    const int y=blockIdx.x,idx=blockIdx.y,t=threadIdx.x;
    src+=size_t(idx)*pitch+y*(4*w+1);
    dst+=(size_t(idx)*h+y)*(3*w);
    if(!t && src[0]!=1)atomicOr(bad,8);
    ++src;
    __shared__ unsigned ends[8];
    unsigned carry=0;
    for(int base=0;base<w;base+=2048){
        int x=base+8*t;
        unsigned vals[8],sum=0;
        #pragma unroll
        for(int i=0;i<8;i++){
            unsigned v=0;
            if(x+i<w){
                const unsigned char* p=src+4*(x+i);
                v=unsigned(p[0])|(unsigned(p[1])<<10)|(unsigned(p[2])<<20);
            }
            vals[i]=sum=add_rgb(sum,v);
        }
        unsigned prefix=warp_prefix_rgb(sum);
        unsigned offset=__shfl_up_sync(0xffffffff,prefix,1);
        if(!(t&31))offset=0;
        if((t&31)==31)ends[t>>5]=prefix;
        __syncthreads();
        if(t<32){
            unsigned partial=warp_prefix_rgb(t<8?ends[t]:0);
            if(t<8)ends[t]=partial;
        }
        __syncthreads();
        offset=add_rgb(carry,add_rgb(offset,t>=32?ends[(t>>5)-1]:0));
        carry=add_rgb(carry,ends[7]);
        #pragma unroll
        for(int i=0;i<8;i++)if(x+i<w){
            unsigned v=add_rgb(offset,vals[i]);
            unsigned char* q=dst+3*(x+i);
            q[0]=v;q[1]=v>>10;q[2]=v>>20;
        }
        if(base+2048<w)__syncthreads();
    }
}
}
void sub_rgb(const unsigned char* src,unsigned char* dst,size_t pitch,int w,int h,int n,int* bad,cudaStream_t st){
    sub_unpredict<<<dim3(h,n),256,0,st>>>(src,dst,pitch,w,h,bad);
    GPU(cudaGetLastError());
}
