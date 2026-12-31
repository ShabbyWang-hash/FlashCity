#pragma once
#include "core.hpp"
#include <cuda_runtime.h>
#include <atomic>

inline void check_cuda(cudaError_t rc,const char* call,const char* file,int line) {
    if(rc!=cudaSuccess) throw std::runtime_error(string(file)+":"+std::to_string(line)+
        " "+call+" "+cudaGetErrorString(rc));
}
#define GPU(call) check_cuda((call), #call, __FILE__, __LINE__)
inline void sync_gpu(){GPU(cudaGetLastError());GPU(cudaDeviceSynchronize());}
inline int ceildiv(int x,int y){ return x/y+(x%y!=0); }
inline std::atomic<size_t> allocated{0},high_water{0};
inline void count_buffer(size_t bytes){
    size_t value=allocated.fetch_add(bytes)+bytes;
    size_t prior=high_water.load();
    while(value>prior&&!high_water.compare_exchange_weak(prior,value)){}
}
template<class T> struct Gpu {
    T* p=nullptr;
    size_t n=0;
    Gpu()=default;
    explicit Gpu(size_t count){resize(count);}
    explicit Gpu(const vector<T>& v){resize(v.size()); upload(v.data());}
    Gpu(const Gpu&)=delete;
    Gpu& operator=(const Gpu&)=delete;
    Gpu(Gpu&& v) noexcept : p(v.p),n(v.n){v.p=nullptr;v.n=0;}
    ~Gpu(){clear();}
    void clear(){
        if(p){cudaFree(p);allocated-=size();p=nullptr;n=0;}
    }
    void resize(size_t count){
        if(n==count)return;
        clear();
        if(count) {
            GPU(cudaMalloc(&p,count*sizeof(T)));
            n=count; count_buffer(size());
        }
    }
    size_t size()const{return n*sizeof(T);}
    void upload(const T* host){GPU(cudaMemcpy(p,host,size(),cudaMemcpyHostToDevice));}
    void download(T* host)const{GPU(cudaMemcpy(host,p,size(),cudaMemcpyDeviceToHost));}
    void zero(){GPU(cudaMemset(p,0,size()));}
    T at(size_t i)const{T value;GPU(cudaMemcpy(&value,p+i,sizeof(T),cudaMemcpyDeviceToHost));return value;}
};
struct Data {
    Gpu<Camera> cams;
    Gpu<unsigned char> rgb,alpha;
    Gpu<int> sources;
    int w,h,n,ncheck,rgb_step;
    int cw()const{return ceildiv(w,rgb_step);}
    int ch()const{return ceildiv(h,rgb_step);}
    Data(const Scene& s,const Options& o) : cams(s.cams),sources(s.sources),w(s.w),h(s.h),n(s.n()),ncheck(o.ncheck),rgb_step(o.compact?2:1){}
};
// Shared read-only view of both the raw FP32 maps and the compact
// fine level. A packed sample never enters a floating-point operation
// until its two channels have been separated.
template<bool confidence>
struct Channel {
    const float* data;
    bool packed;
    __host__ __device__ explicit operator bool()const{return data!=nullptr;}
#ifdef __CUDACC__
    __device__ float operator[](int index)const{
        float value=data[index];
        if(!packed)return value;
        unsigned word=__float_as_uint(value);
        if constexpr(confidence)return __fmul_rn(float(word&255u),1.f/40.f);
        return __uint_as_float(word&~255u);
    }
#endif
};
struct Depth {
    bool packed=false;
    Channel<false> values()const{return {z.p,packed};}
    Channel<true> weights()const{return {packed?z.p:conf.p,packed};}
    V vertical{};float floor=0;
    int w=0,h=0,n=0,step=1;
    Gpu<float> z;
    Gpu<float> conf;
    Gpu<short2> slope;
    Gpu<char2> compact_slope;
    void init(int W,int H,int N,int S) {
        w=ceildiv(W,S); h=ceildiv(H,S); n=N; step=S;
        require(size_t(w)*h*n<2147483647,"Too many depth samples for one batch");
        z.resize(size_t(w)*h*n);
    }
};
struct Record {
    Timer overall;
    std::map<string,double> values;
    void metric(const string& name,double x){
        values[name]=x;std::printf("%s %.6f\n",name.c_str(),x);std::fflush(stdout);
    }
    void stage(const string& name,Timer& t){
        sync_gpu();metric(name+"_s",t.elapsed()); t=Timer{};
    }
};
void rectify(Scene&,Data&,const Options&,Record&);
void match(Scene&,Data&,Depth&,const Options&,Record&);
void fuse(const Scene&,Data&,Depth&,const Options&,Record&);
void relay(const Scene&,Data&,Depth&,const Options&,Record&);
void tile_planes(Data&,Depth&,const Options&,Record&);
void bridge(const Scene&,Data&,Depth&,const Options&,Record&);
void complete(const Scene&,Data&,Depth&,const Options&,Record&);

void shrink_rgb(const unsigned char*,unsigned char*,int,int,int,cudaStream_t);
void sub_rgb(const unsigned char*,unsigned char*,size_t,int,int,int,int*,cudaStream_t);
void unfilter_png(const unsigned char*,unsigned char*,int,int,int*,cudaStream_t,bool);
void yuv420_to_rgb(const unsigned char*,unsigned char*,int,int,cudaStream_t);

void area_resize(const unsigned char* src,unsigned char* dst,int src_w,int src_h,
                 int w,int h,float scale_x,float scale_y,int channels,cudaStream_t stream);
bool gpu_jpeg(const Scene& s,const Options& o,unsigned char* dst);

void batched_unfilter(const unsigned char*,unsigned char*,size_t,int,int,int,int*,cudaStream_t);
void batched_rgb(const unsigned char*,unsigned char*,size_t,int,int,int,int*,cudaStream_t);
void gpu_png(const Scene&,const Options&,int,unsigned char*);

void derive_planes(const Scene&,Data&,Depth&,const Options&,Record&);
