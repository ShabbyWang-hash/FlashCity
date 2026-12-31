#include "device.cuh"
#include <cub/block/block_scan.cuh>
#include <turbojpeg.h>
#include <omp.h>
#include <future>
#include <climits>
#include "entropy.cuh"
#include "readers.hpp"
#include "inverse.cuh"
#include "unstuff.cuh"
#include "half_rgb.hpp"
#include "resample.cuh"

namespace entropy {
// The complete decoder specializes the baseline interleaved scans produced
// for the GauU cameras. Unsupported markers, nonuniform tables or failed
// boundary convergence are errors. The regular path uses libturbojpeg.
struct Pages {
    u8* data=nullptr;
    explicit Pages(size_t bytes){GPU(cudaMallocHost(&data,bytes));}
    ~Pages(){if(data)cudaFreeHost(data);}
};
struct Reader {
    const Scene& s;
    const Options& o;
    vector<size_t> sizes;
    int words=0;
    Frame first;
    vector<int> length;
    vector<int2> scans;
    struct Compressed {
        std::unique_ptr<u8[]> buffer;
        size_t length;
        u8* data()const{return buffer.get();}
        size_t size()const{return length;}
    };
    Compressed file(int idx)const{
        fs::path path=o.input/o.images/s.names[idx];
        std::ifstream source(path,std::ios::binary);
        source.exceptions(std::ios::badbit|std::ios::failbit);
        Compressed data{std::unique_ptr<u8[]>(new u8[sizes[idx]]),sizes[idx]};
        source.read(reinterpret_cast<char*>(data.data()),data.size());
        return data;
    }
    Reader(const Scene& scene,const Options& opt,int batch):s(scene),o(opt),length(batch),scans(batch){
        for(int i=0;i<s.n();i++){
            size_t bytes=s.jpeg_files.empty()?fs::file_size(o.input/o.images/s.names[i]):s.jpeg_files[i].size();
            check(bytes>0 && bytes<=(128u<<20),"unsupported compressed size");
            sizes.push_back(bytes);
        }
        words=ceildiv(int(*std::max_element(sizes.begin(),sizes.end()))+16,128)*32;
        if(s.jpeg_files.empty()){
            auto data=file(0);first=parse(data.data(),data.size());
        }else first=parse(s.jpeg_files[0].data(),s.jpeg_files[0].size());
        check(s.original_w==first.width && s.original_h==first.height,"unexpected dimensions");
        check(first.mcus()<(1<<20),"too many MCUs");
    }
    double read(int base,int n,u8* dst){
        Timer t;
        string failure;
        int lanes=std::min(n,o.threads);
        #pragma omp parallel for num_threads(lanes) schedule(dynamic,1)
        for(int i=0;i<n;++i){
            try{
                auto bytes=dst+size_t(i)*words*4;
                Compressed source{};
                const int id=base+i;
                if(!s.jpeg_files.empty()){
                    std::memcpy(bytes,s.jpeg_files[id].data(),sizes[id]);
                }else if(o.stream_jpeg){
                    std::ifstream in(o.input/o.images/s.names[id],std::ios::binary);
                    in.exceptions(std::ios::badbit|std::ios::failbit);
                    in.read(reinterpret_cast<char*>(bytes),sizes[id]);
                }else source=file(id);
                auto f=parse(o.stream_jpeg?bytes:source.data(),sizes[id]);
                check(f.width==first.width && f.height==first.height,"inconsistent dimensions");
                for(int k=0;k<4;++k)check(f.huff[k]==first.huff[k],"nonuniform Huffman tables");
                for(int k=0;k<2;++k)check(f.q[k]==first.q[k],"nonuniform quantizers");
                if(o.stream_jpeg){
                    check(f.length>2 && bytes[sizes[id]-2]==255 && bytes[sizes[id]-1]==217,"invalid EOI");
                    scans[i]={int(f.first),int(f.length-2)};
                    continue;
                }
                length[i]=copy_scan(bytes,source.data()+f.first,f.length);
                check(length[i]>0,"empty entropy scan");
                std::fill(bytes+length[i],bytes+size_t(words)*4,255);
            }catch(const std::exception& e){
                #pragma omp critical
                failure=string(e.what())+" at "+s.names[base+i];
            }
        }
        if(!failure.empty())throw Unsupported(failure);
        return t.elapsed();
    }
    void audit_fine(int base,int n,const u8* source){
        size_t stride=size_t(s.w)*s.h*3;
        vector<u8> actual(n*stride);
        GPU(cudaMemcpy(actual.data(),source,n*stride,cudaMemcpyDeviceToHost));
        size_t count=0;int worst=0;
        #pragma omp parallel num_threads(o.threads) reduction(+:count) reduction(max:worst)
        {
            half_rgb::Reader reference(first.width,first.height,s.w,s.h);
            vector<u8> dst(stride);
            #pragma omp for schedule(dynamic,1)
            for(int i=0;i<n;++i){
                auto raw=file(base+i);
                vector<u8> src(raw.data(),raw.data()+raw.size());
                reference.decode(src,dst.data(),first.width==s.w && first.height==s.h);
                auto p=actual.data()+size_t(i)*stride;
                if(std::memcmp(dst.data(),p,stride)){
                    for(size_t k=0;k<stride;++k){
                        int delta=std::abs(int(dst[k])-int(p[k]));
                        worst=std::max(worst,delta);
                        count+=delta!=0;
                    }
                }
            }
        }
        std::printf("fine_audit first %d photos %d bytes %zu unequal %zu max %d\n",base,n,stride*n,count,worst);
        check(count==0,"resized RGB output differs from CPU reference");
    }
    void audit(int base,int n,const u8* source){
        size_t stride=size_t(first.width)*first.height*3;
        auto tj=tjInitDecompress();
        check(tj!=nullptr,"TurboJPEG initialization");
        vector<u8> reference(stride),actual(stride);
        size_t count=0;
        int worst=0;
        for(int i=0;i<n;++i){
            auto raw=file(base+i);
            int rc=tjDecompress2(tj,raw.data(),raw.size(),reference.data(),first.width,0,first.height,TJPF_RGB,TJFLAG_FASTUPSAMPLE);
            check(rc==0,"TurboJPEG audit failed");
            GPU(cudaMemcpy(actual.data(),source+i*stride,stride,cudaMemcpyDeviceToHost));
            if(reference!=actual){
                for(size_t k=0;k<stride;++k){
                    int delta=std::abs(int(reference[k])-int(actual[k]));
                    worst=std::max(worst,delta);
                    count+=delta!=0;
                }
            }
        }
        tjDestroy(tj);
        std::printf("jpeg_audit first %d photos %d bytes %zu unequal %zu max %d\n",base,n,stride*n,count,worst);
        check(count==0,"output differs from TurboJPEG");
    }
};

template<int chunk>
void decode(const Scene& s,const Options& o,u8* dst){
    int batch=std::min(o.gpu_jpeg,s.n());
    Reader reader(s,o,batch);
    int w=reader.first.width,h=reader.first.height;
    int units=reader.first.mcus();
    int stride=reader.words,segments=ceildiv(stride*4,chunk);
    size_t slots=size_t(batch)*segments;
    check(slots<INT_MAX && size_t(stride)*batch<INT_MAX,"choose a smaller JPEG batch");
    Pages pages(size_t(stride)*batch*4);
    Tables table(reader.first,o.duo_jpeg,o.wide_jpeg);
    Gpu<u32> code(table.t),paired;
    if(o.duo_jpeg){paired.resize(table.duo.size());paired.upload(table.duo.data());}
    for(int j=0;j<2;++j)GPU(cudaMemcpyToSymbol(quant,reader.first.q[j].data(),64,64*j));
    Gpu<u32> stream(size_t(stride)*batch),status(2),prefix(slots),a(slots),b(slots);
    Gpu<Entry> entries(slots);
    int split=o.jpeg_parts;
    check(size_t(segments)*split<INT_MAX-256,"JPEG subdivision too fine");
    Gpu<u32> boundaries(split>1?slots*split:0);
    Gpu<int> lengths(batch);
    Gpu<short> coeff(size_t(units)*384*batch);
    bool resize=s.w!=w || s.h!=h;
    Gpu<u8> pixels(resize?size_t(w)*h*3*batch:0);
    bool fine=o.raw_half||o.raw_full;
    FineRGB decoder;
    if(fine)decoder.allocate(w,h,s,batch,resize);
    int stripes=ceildiv(stride*4,stripe_bytes);
    bool pipeline=o.stream_jpeg;
    Gpu<u8> input(pipeline?size_t(stride)*4*batch:0);
    Gpu<unsigned> offsets(pipeline?size_t(stripes)*batch:0);
    Gpu<int2> scans(pipeline?batch:0);
    Conveyor transfer;
    if(pipeline)transfer.create();
    int repairs=0;
    ReaderThread feeder(o.reader_pool);
    auto first=[&](){return reader.read(0,batch,pages.data);};
    double io=o.reader_pool?feeder.submit(first).get():first();
    double waiting=0,upload=0,entropy_time=0,inverse_time=0;
    double predict=0,walktime=0,repair_time=0;
    for(int base=0;base<s.n();base+=batch){
        Timer t;
        int n=std::min(batch,s.n()-base),words=stride*n;
        u8* image=dst+size_t(base)*s.w*s.h*3;
        u8* full=resize?pixels.p:image;
        GPU(cudaMemset(status.p,0,8));
        if(pipeline){
            if(!base)GPU(cudaMemcpy(input.p,pages.data,size_t(words)*4,cudaMemcpyHostToDevice));
            GPU(cudaMemcpy(scans.p,reader.scans.data(),n*sizeof(int2),cudaMemcpyHostToDevice));
            dim3 tiles(ceildiv(stripes,8),n);
            u8* packed=reinterpret_cast<u8*>(stream.p);
            unpack_scans<false><<<tiles,256>>>(input.p,packed,scans.p,stride*4,offsets.p,stripes,lengths.p,status.p);
            allocation<<<n,256>>>(offsets.p,stripes,lengths.p);
            unpack_scans<true><<<tiles,256>>>(input.p,packed,scans.p,stride*4,offsets.p,stripes,lengths.p,status.p);
            GPU(cudaEventRecord(transfer.consumed));
        }else{
            GPU(cudaMemcpy(stream.p,pages.data,size_t(words)*4,cudaMemcpyHostToDevice));
            GPU(cudaMemcpy(lengths.p,reader.length.data(),n*sizeof(int),cudaMemcpyHostToDevice));
            swap_order<<<ceildiv(words,256),256>>>(stream.p,stream.p,words);
        }
        std::future<double> next_batch;
        if(base+n<s.n())next_batch=feeder.submit([&,first=base+n,count=std::min(batch,s.n()-base-n)]{
            double elapsed=reader.read(first,count,pages.data);
            if(pipeline){
                GPU(cudaSetDevice(0));
                GPU(cudaStreamWaitEvent(transfer.upload,transfer.consumed));
                GPU(cudaMemcpyAsync(input.p,pages.data,size_t(stride)*4*count,cudaMemcpyHostToDevice,transfer.upload));
                GPU(cudaStreamSynchronize(transfer.upload));
            }
            return elapsed;
        });
        GPU(cudaMemset(coeff.p,0,size_t(n)*units*384*sizeof(short)));
        if(o.io_stats){sync_gpu();upload+=t.elapsed();t=Timer{};}
        dim3 blocks(ceildiv(segments,128),n);
        Job job{stream.p,code.p,entries.p,prefix.p,status.p,coeff.p,0,units,segments,lengths.p,stride,o.jpeg_trial};
        reconcile<chunk,0><<<blocks,128>>>(job,b.p,a.p);
        if(o.io_stats){sync_gpu();predict+=t.elapsed();t=Timer{};}
        if(split>1){
            job.boundaries=boundaries.p;job.split=split;
            job.shift=__builtin_ctz(unsigned(chunk*8/split));
            reconcile<chunk,1,true><<<blocks,128>>>(job,a.p,b.p);
        }else reconcile<chunk,1><<<blocks,128>>>(job,a.p,b.p);
        if(o.io_stats){sync_gpu();walktime+=t.elapsed();t=Timer{};}
        int iteration=0;
        do{
            GPU(cudaMemset(status.p,0,4));
            if(split>1)reconcile<chunk,2,true><<<blocks,128>>>(job,b.p,a.p);
            else reconcile<chunk,2><<<blocks,128>>>(job,b.p,a.p);
            std::swap(a.p,b.p);
            check(++iteration<=64,"segment states did not converge");
        }while(status.at(0));
        repairs+=iteration;
        locations<chunk><<<n,256>>>(job);
        if(o.io_stats){sync_gpu();repair_time+=t.elapsed();t=Timer{};}
        if(split>1){
            job.code=paired.p;
            recover_intervals<chunk><<<dim3(ceildiv(segments*split,128),n),128>>>(job);
        }else if(o.duo_jpeg){
            job.code=paired.p;
            recover<chunk,true><<<blocks,128>>>(job);
        }else recover<chunk><<<blocks,128>>>(job);
        if(o.io_stats){sync_gpu();entropy_time+=t.elapsed();t=Timer{};}
        restore_dc<<<dim3(n,3),256>>>(coeff.p,units,status.p);
        if(fine){
            inverse<4,true><<<dim3(ceildiv(units,4),n),192>>>(coeff.p,decoder.planes.p,w,h,ceildiv(w,16),units);
            decoder.convert(w,h,n,s,full,image);
        }else inverse<4><<<dim3(ceildiv(units,4),n),192>>>(coeff.p,full,w,h,ceildiv(w,16),units);
        if(resize&&!fine){
            for(int i=0;i<n;++i)area_resize(full+size_t(i)*w*h*3,image+size_t(i)*s.w*s.h*3,
                w,h,s.w,s.h,float(w)/s.w,float(h)/s.h,3,nullptr);
        }
        GPU(cudaGetLastError());
        unsigned flags=status.at(1);
        check(!(flags&4),"invalid stuffing or restart marker");
        check(!flags,"invalid coefficients or entropy scan");
        if(o.io_stats){inverse_time+=t.elapsed();t=Timer{};}
        if(o.audit_jpeg){
            if(fine)reader.audit_fine(base,n,image);
            else reader.audit(base,n,full);
        }
        if(next_batch.valid()){
            Timer wait;
            io+=next_batch.get();
            waiting+=wait.elapsed();
        }
    }
    if(o.io_stats)std::printf("jpeg_batch_seconds read %.6f waiting %.6f upload %.6f entropy %.6f inverse %.6f repairs %d\n",
        io,waiting,upload,predict+walktime+repair_time+entropy_time,inverse_time,repairs);
    if(o.io_stats)std::printf("jpeg_phases predict %.6f walk %.6f repair %.6f recover %.6f\n",
        predict,walktime,repair_time,entropy_time);
}
}
bool gpu_jpeg(const Scene& s,const Options& o,unsigned char* target) try {
    if(o.jpeg_chunk==512)entropy::decode<512>(s,o,target);
    if(o.jpeg_chunk==1024)entropy::decode<1024>(s,o,target);
    if(o.jpeg_chunk==2048)entropy::decode<2048>(s,o,target);
    if(o.jpeg_chunk==4096)entropy::decode<4096>(s,o,target);
    return true;
} catch(const entropy::Unsupported& e){
    if(!o.auto_jpeg)throw;
    std::fprintf(stderr,"Using CPU decoder (%s)\n",e.what());
    return false;
}
