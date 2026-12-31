#pragma once
#ifdef TWIN_NVJPEG
#include <nvjpeg.h>

namespace {
inline void jpeg_result(nvjpegStatus_t rc,const char* name) {
    if(rc!=NVJPEG_STATUS_SUCCESS)
        throw std::runtime_error(string(name)+" failed, nvJPEG status "+std::to_string(int(rc)));
}
struct DecodeState {
    nvjpegHandle_t handle=nullptr;
    nvjpegJpegState_t state=nullptr;
    cudaStream_t stream=nullptr;
    void init(){
        GPU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        jpeg_result(nvjpegCreate(NVJPEG_BACKEND_GPU_HYBRID,nullptr,&handle),"nvjpegCreate");
        jpeg_result(nvjpegJpegStateCreate(handle,&state),"nvjpegJpegStateCreate");
    }
    ~DecodeState(){
        if(stream)cudaStreamSynchronize(stream);
        if(state)nvjpegJpegStateDestroy(state);
        if(handle)nvjpegDestroy(handle);
        if(stream)cudaStreamDestroy(stream);
    }
};
// Two batches of compressed photographs stay resident. Stage new bytes while
// nvJPEG's GPU backend is processing the preceding batch on its own stream.
void batched_jpeg(const Scene& s,const Options& opt,unsigned char* rgb,int channels) {
    int cap=std::min(opt.nvjpeg,s.n());
    // Keep the last batch large enough for the GPU entropy decoder.
    int batch=ceildiv(s.n(),ceildiv(s.n(),cap));
    vector<vector<unsigned char>> input(2*batch);
    vector<nvjpegImage_t> dest(2*batch);
    vector<const unsigned char*> src(2*batch);
    vector<size_t> length(2*batch);
    DecodeState ctx;
    ctx.init();
    string failure;
    int active=0;
    for(int base=0,off=0;base<s.n();base+=batch,off=batch-off){
        int n=std::min(batch,s.n()-base);
        #pragma omp parallel for schedule(dynamic,1) num_threads(opt.threads)
        for(int i=0;i<n;++i){
            int id=off+i;
            try{
                auto path=opt.input/opt.images/s.names[base+i];
                auto& data=input[id];
                size_t bytes=fs::file_size(path);
                data.resize(bytes);
                std::ifstream f(path,std::ios::binary);
                f.exceptions(std::ios::badbit|std::ios::failbit);
                f.read(reinterpret_cast<char*>(data.data()),bytes);
                int count,w[NVJPEG_MAX_COMPONENT],h[NVJPEG_MAX_COMPONENT];
                nvjpegChromaSubsampling_t subsampling;
                jpeg_result(nvjpegGetImageInfo(ctx.handle,data.data(),bytes,&count,&subsampling,w,h),"nvjpegGetImageInfo");
                require(w[0]==s.w && h[0]==s.h,"JPEG dimensions mismatch "+s.names[base+i]);
                src[id]=data.data();
                length[id]=bytes;
                dest[id].channel[0]=rgb+size_t(base+i)*s.w*s.h*channels;
                dest[id].pitch[0]=s.w*channels;
            }catch(const std::exception& e){
                #pragma omp critical
                failure=e.what();
            }
        }
        GPU(cudaStreamSynchronize(ctx.stream));
        require(failure.empty(),failure);
        if(n!=active) {
            jpeg_result(nvjpegDecodeBatchedInitialize(ctx.handle,ctx.state,n,opt.threads,
                channels==1?NVJPEG_OUTPUT_Y:NVJPEG_OUTPUT_RGBI),"nvjpegDecodeBatchedInitialize");
            active=n;
        }
        jpeg_result(nvjpegDecodeBatched(ctx.handle,ctx.state,src.data()+off,length.data()+off,
                                       dest.data()+off,ctx.stream),"nvjpegDecodeBatched");
    }
    GPU(cudaStreamSynchronize(ctx.stream));
}
}
#else
static void batched_jpeg(const Scene&,const Options&,unsigned char*,int) {
    throw std::runtime_error("nvJPEG unavailable in this build. Use the default TurboJPEG decoder.");
}
#endif
