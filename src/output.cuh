#pragma once
#include "device.cuh"
#include <cerrno>
#include <fcntl.h>
#include <future>
#include <unistd.h>
#include <sstream>
#include <sys/mman.h>

// Pack on the GPU, then transfer to a bounded ring of host buffers. Writes
// to disjoint offsets can overlap each other and later D2H transfers. All
// workers are joined before the final rename and the end of the timer.
class Output {
    struct Descriptor {
        int fd=-1;
        ~Descriptor(){if(fd>=0)::close(fd);}
    };
    struct Mapping {
        char* address=nullptr;
        size_t bytes=0;
        void open(int fd,size_t length) {
            int rc=::posix_fallocate(fd,0,off_t(length));
            require(rc==0,"Cannot reserve output space: "+string(std::strerror(rc)));
            void* p=::mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
            require(p!=MAP_FAILED,"Cannot map output");
            bytes=length;address=static_cast<char*>(p);
        }
        void finish(){
            if(!address)return;
            require(::munmap(address,bytes)==0,"Cannot unmap output");
            address=nullptr;
        }
        ~Mapping(){if(address)::munmap(address,bytes);}
    };
    struct Packet {
        char* data=nullptr;
        std::future<void> pending;
        ~Packet(){
            if(pending.valid())pending.wait();
            if(data)cudaFreeHost(data);
        }
    };
    fs::path temp,final;
    Descriptor file;
    Mapping mapping;
    std::ofstream stream;
    vector<std::future<void>> prepare;
    vector<Packet> packets;
    vector<char> host;
    size_t next=0,pos=0,capacity;
    static void write_all(int fd,const char* data,size_t n,size_t start) {
        while(n>0) {
            auto written=::pwrite(fd,data,n,off_t(start));
            if(written<0 && errno==EINTR)continue;
            if(written<=0)throw std::runtime_error("Could not write PLY data: "+string(std::strerror(errno)));
            data+=written;n-=written;start+=written;
        }
    }
public:
    Output(const fs::path& path,const string& header,size_t bytes,int workers,size_t max_chunk,bool mapped,int prepare_workers=0):
        temp(path.string()+".tmp"),final(path),packets(workers),capacity(max_chunk) {
        if(workers==0){
            stream.exceptions(std::ios::badbit|std::ios::failbit);
            stream.open(temp,std::ios::binary);
            stream<<header;
            host.resize(capacity);
        }else{
            file.fd=::open(temp.c_str(),O_CREAT|O_EXCL|(mapped?O_RDWR:O_WRONLY)|O_CLOEXEC,0666);
            require(file.fd>=0,"Cannot open "+temp.string());
            require(::ftruncate(file.fd,off_t(header.size()+bytes))==0,"Failed to size "+temp.string());
            if(mapped){
                mapping.open(file.fd,header.size()+bytes);
                std::memcpy(mapping.address,header.data(),header.size());
#ifdef MADV_POPULATE_WRITE
                // Allocate writable pages ahead of D2H, without touching the
                // data itself. This Linux hint is optional and may fail.
                constexpr size_t step=2u<<20;
                for(int i=0;i<prepare_workers;++i){
                    prepare.emplace_back(std::async(std::launch::async,[this,i,prepare_workers,step]{
                        for(size_t start=i*step;start<mapping.bytes;start+=prepare_workers*step){
                            if(::madvise(mapping.address+start,std::min(step,mapping.bytes-start),
                                      MADV_POPULATE_WRITE)!=0)break;
                        }
                    }));
                }
#endif
            }else write_all(file.fd,header.data(),header.size(),0);
            for(auto& p:packets)GPU(cudaMallocHost(&p.data,capacity));
        }
        pos=header.size();
    }
    // A provisional mapping has no visible output. It may grow before
    // the first byte is packed. All workers must leave before remapping.
    void header(const string& header,size_t bytes) {
        require(mapping.address && pos==0,"Expected unused staged output");
        size_t size=header.size()+bytes;
        if(mapping.bytes<size){
            for(auto& task:prepare)task.get();
            prepare.clear();
            mapping.finish();
            require(::ftruncate(file.fd,off_t(size))==0,"Could not grow mesh file");
            mapping.open(file.fd,size);
        }
        std::memcpy(mapping.address,header.data(),header.size());
        pos=header.size();
    }
    void transfer(const void* gpu,size_t n,cudaStream_t lane=nullptr) {
        require(n<=capacity,"Invalid PLY chunk size");
        if(packets.empty()){
            GPU(cudaMemcpy(host.data(),gpu,n,cudaMemcpyDeviceToHost));
            stream.write(host.data(),n);
        }else{
            auto& p=packets[next];
            if(p.pending.valid())p.pending.get();
            if(lane){
                GPU(cudaMemcpyAsync(p.data,gpu,n,cudaMemcpyDeviceToHost,lane));
                GPU(cudaStreamSynchronize(lane));
            }else GPU(cudaMemcpy(p.data,gpu,n,cudaMemcpyDeviceToHost));
            if(mapping.address){
                require(pos<=mapping.bytes && n<=mapping.bytes-pos,"Output mapping exceeded");
                p.pending=std::async(std::launch::async,[dst=mapping.address+pos,data=p.data,n]{
                    std::memcpy(dst,data,n);
                });
            }else p.pending=std::async(std::launch::async,write_all,file.fd,p.data,n,pos);
            next=(next+1)%packets.size();
        }
        pos+=n;
    }
    void finish() {
        for(auto& p:packets)if(p.pending.valid())p.pending.get();
        if(packets.empty())stream.close();
        else {
            for(auto& task:prepare)task.get();
            bool shrink=mapping.address && pos<mapping.bytes;
            mapping.finish();
            if(shrink)require(::ftruncate(file.fd,off_t(pos))==0,"Could not truncate staged PLY");
            auto status=::close(file.fd);file.fd=-1;
            require(status==0,"Could not finish writing "+temp.string());
        }
        require(fs::file_size(temp)==pos,"Incomplete PLY file");
        fs::rename(temp,final);
    }
};
