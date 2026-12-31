// Optional raw DEFLATE batch path for trusted RGBA PNG files.
// Validate the PNG chunk CRCs on the host, decompress on the GPU, then
// verify decoder status, sizes and Adler-32 before using the photographs.
#include "device.cuh"
#ifdef TWIN_NVCOMP
#include "inflate.hpp"
#include "color_reduce.cuh"
#include <nvcomp/deflate.h>
#include <future>
#include <omp.h>

namespace {
using u8=unsigned char;
size_t aligned(size_t bytes){return (bytes+255)&~size_t(255);}
struct Backend {
    void* handle=nullptr;
    decltype(&nvcompBatchedDeflateDecompressAsync) decode=nullptr;
    decltype(&nvcompBatchedDeflateDecompressGetTempSize) query=nullptr;
    Backend(){
        handle=dlopen("libnvcomp.so.6",RTLD_NOW|RTLD_LOCAL);
        require(handle!=nullptr,"--gpu-png needs the nvCOMP 6 shared library");
        decode=reinterpret_cast<decltype(decode)>(dlsym(handle,"nvcompBatchedDeflateDecompressAsync"));
        query=reinterpret_cast<decltype(query)>(dlsym(handle,"nvcompBatchedDeflateDecompressGetTempSize"));
        require(decode && query,"Missing nvCOMP 6 API");
    }
    ~Backend(){if(handle)dlclose(handle);}
};
struct Lane {
    cudaStream_t st=nullptr;
    u8* data=nullptr;
    void init(size_t bytes){
        GPU(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        if(bytes)GPU(cudaMallocHost(&data,bytes));
    }
    ~Lane(){
        if(st){cudaStreamSynchronize(st);cudaStreamDestroy(st);}
        if(data)cudaFreeHost(data);
    }
};
struct StreamInfo {
    size_t size;
    unsigned checksum;
};
__global__ void check_output(const u8* input,size_t pitch,int size,const StreamInfo* info,
        const size_t* lengths,const nvcompStatus_t* status,int* bad){
    int id=blockIdx.x,k=threadIdx.x;
    if(status[id]!=nvcompSuccess || lengths[id]!=size){
        if(!k)atomicOr(bad,2);
        return;
    }
    // B = n + sum_{i=0}^{n-1} (n-i)*byte[i], reduced modulo 65521.
    const u8* data=input+size_t(id)*pitch;
    unsigned long long a=0,b=0;
    for(int i=k;i<size;i+=256){
        unsigned x=data[i];
        a+=x;b+=static_cast<unsigned long long>(x)*(size-i);
    }
    #pragma unroll
    for(int d=16;d>0;d>>=1){
        a+=__shfl_down_sync(0xffffffff,a,d);
        b+=__shfl_down_sync(0xffffffff,b,d);
    }
    __shared__ ulonglong2 partial[8];
    if(!(k&31))partial[k/32]={a,b};
    __syncthreads();
    if(k==0){
        a=1;b=size;
        for(auto entry:partial){a+=entry.x;b+=entry.y;}
        unsigned value=(unsigned(b%65521)<<16)|unsigned(a%65521);
        if(value!=info[id].checksum)atomicOr(bad,4);
    }
}
struct Pack {
    Gpu<u8> input;
    vector<StreamInfo> info;
    vector<const void*> ptrs;
    vector<size_t> sizes;
    Pack(size_t bytes,int n):input(bytes),info(n),ptrs(n),sizes(n){}
    double load(const Scene& s,const Options& o,const vector<size_t>& start,
                int base,int count,vector<Lane>& lanes){
        Timer t;
        string error;
        #pragma omp parallel num_threads(lanes.size())
        {
            auto& lane=lanes[omp_get_thread_num()];
            Inflate inflate;
            vector<u8> buf;
            #pragma omp for schedule(dynamic,1)
            for(int i=0;i<count;++i)try{
                int j=base+i;
                fs::path path=o.input/o.images/s.names[j];
                size_t bytes=fs::file_size(path);
                require(bytes<=start[j+1]-start[j],"Changed PNG input");
                buf.resize(bytes);
                std::ifstream f(path,std::ios::binary);
                require(bool(f.read(reinterpret_cast<char*>(buf.data()),bytes)),"Short PNG read");
                require(bytes>=8 && !std::memcmp(buf.data(),"\211PNG\r\n\032\n",8),"Invalid PNG signature");
                auto& payload=inflate.payload(buf,s.original_w,s.original_h);
                size_t n=payload.size();
                require(n>=7 && (payload[0]&15)==8 && (payload[0]>>4)<=7 &&
                    ((int(payload[0])*256+payload[1])%31==0) && !(payload[1]&32),"Invalid PNG zlib header");
                unsigned adler=0;
                for(int k=0;k<4;++k)adler=(adler<<8)|payload[n-4+k];
                u8* dst=input.p+(start[j]-start[base]);
                info[i]={n-6,adler};ptrs[i]=dst;sizes[i]=n-6;
                GPU(cudaStreamSynchronize(lane.st));
                std::memcpy(lane.data,payload.data()+2,n-6);
                GPU(cudaMemcpyAsync(dst,lane.data,n-6,cudaMemcpyHostToDevice,lane.st));
            }catch(const std::exception& ex){
                #pragma omp critical
                error=string(ex.what())+" at "+s.names[base+i];
            }
        }
        for(auto& lane:lanes)GPU(cudaStreamSynchronize(lane.st));
        require(error.empty(),error);
        return t.elapsed();
    }
};
}
void gpu_png(const Scene& s,const Options& o,int photos,u8* destination){
    Backend lib;
    int batch=std::min(photos,o.gpu_png);
    int w=s.original_w,h=s.original_h;
    require(h<=4096 && w<=8192 && h>=s.h && w>=s.w,"Unsupported PNG size");
    size_t size=size_t(4*w+1)*h,pitch=aligned(size);
    size_t small=o.raw_full?size_t(s.w)*s.h*3:size_t(ceildiv(s.w,2))*ceildiv(s.h,2)*3;
    bool resize=w!=s.w||h!=s.h;
    require(!resize||(o.raw_full&&!o.sub_png),"Decode original PNG samples before reduction");
    color_reduce::Plan filter;
    Gpu<u8> full;
    if(resize){
        full.resize(size_t(batch)*w*h*3);
        filter.init(w,h,s.w,s.h,batch);
    }
    vector<size_t> start(photos+1);
    size_t maximum=0,capacity[2]{};
    for(int i=0;i<photos;++i){
        size_t bytes=aligned(fs::file_size(o.input/o.images/s.names[i]));
        require(bytes>0 && bytes<=128u<<20,"Unsupported PNG file size");
        maximum=std::max(maximum,bytes);
        start[i+1]=start[i]+bytes;
        int job=i/batch;
        capacity[job%2]=std::max(capacity[job%2],start[i+1]-start[job*batch]);
    }
    const auto opts=nvcompBatchedDeflateDecompressDefaultOpts;
    Lane work;work.init(0);
    size_t tmp_bytes=0;
    require(lib.query(batch,size,opts,&tmp_bytes,batch*size,work.st)==nvcompSuccess,"Cannot plan GPU DEFLATE");
    Gpu<u8> scratch(std::max(size_t(1),tmp_bytes)),raw(batch*pitch);
    Gpu<int> bad(1);bad.zero();
    vector<void*> ptrs(batch);
    for(int i=0;i<batch;++i)ptrs[i]=raw.p+i*pitch;
    Gpu<void*> decoded(ptrs);
    Gpu<const void*> inputs(batch);
    Gpu<size_t> lengths(batch),sizes(batch),limits(vector<size_t>(batch,size));
    Gpu<StreamInfo> info(batch);
    Gpu<nvcompStatus_t> status(batch);
    Pack packs[2]={{capacity[0],batch},{capacity[1],batch}};
    vector<Lane> lanes(std::min(o.png_readers,batch));
    for(auto& x:lanes)x.init(maximum);
    double load=packs[0].load(s,o,start,0,batch,lanes),wait=0;
    for(int base=0;base<photos;base+=batch){
        int n=std::min(batch,photos-base);
        auto& pack=packs[(base/batch)&1];
        auto stream=work.st;
        GPU(cudaMemcpyAsync(inputs.p,pack.ptrs.data(),n*sizeof(void*),cudaMemcpyHostToDevice,stream));
        GPU(cudaMemcpyAsync(sizes.p,pack.sizes.data(),n*sizeof(size_t),cudaMemcpyHostToDevice,stream));
        GPU(cudaMemcpyAsync(info.p,pack.info.data(),n*sizeof(StreamInfo),cudaMemcpyHostToDevice,stream));
        auto rc=lib.decode(inputs.p,sizes.p,limits.p,lengths.p,n,scratch.p,tmp_bytes,decoded.p,opts,status.p,stream);
        require(rc==nvcompSuccess,"GPU DEFLATE failed");
        check_output<<<n,256,0,stream>>>(raw.p,pitch,int(size),info.p,lengths.p,status.p,bad.p);
        auto dest=destination+size_t(base)*small;
        if(o.sub_png)sub_rgb(raw.p,dest,pitch,w,h,n,bad.p,stream);
        else if(o.raw_full){
            batched_rgb(raw.p,resize?full.p:dest,pitch,w,h,n,bad.p,stream);
            if(resize)filter.convert(w,h,s.w,s.h,n,full.p,dest,stream);
        }
        else batched_unfilter(raw.p,destination+size_t(base)*small,pitch,s.w,s.h,n,bad.p,stream);
        // The next compressed slab is independent of the active one.
        if(base+n<photos)load+=packs[1-((base/batch)&1)].load(s,o,start,base+n,std::min(batch,photos-base-n),lanes);
        Timer t;
        GPU(cudaStreamSynchronize(stream));
        wait+=t.elapsed();
    }
    require(bad.at(0)==0,"GPU PNG error: check DEFLATE, Adler-32, filters and alpha");
    if(o.io_stats)std::printf("png_batch_seconds read %.6f waiting %.6f gpu_photos %d\n",load,wait,photos);
}
#else
void gpu_png(const Scene&,const Options&,int,unsigned char*){
    throw std::runtime_error("--gpu-png requires a build with NVCOMP_ROOT set");
}
#endif
