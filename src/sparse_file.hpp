#pragma once
#include "core.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
// Read-only mapping for the immutable, variable-length SfM tables. In
// particular, a sparse calibration probe only reads a fraction of images.bin.
class SparseFile {
    const unsigned char* map_=nullptr;
    size_t bytes_=0;
    vector<unsigned char> copied;
public:
    SparseFile(const SparseFile&)=delete;
    SparseFile& operator=(const SparseFile&)=delete;
    SparseFile(const fs::path& path,bool mapped){
        if(mapped){
            int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
            if(fd>=0){
                struct stat st{};
                if(!::fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_size>0){
                    void* p=::mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
                    if(p!=MAP_FAILED){
                        map_=static_cast<const unsigned char*>(p);
                        bytes_=st.st_size;
                    }
                }
                ::close(fd);
            }
        }
        if(map_)return;
        std::ifstream stream(path,std::ios::binary|std::ios::ate);
        require(stream.good(),"Cannot read "+path.string());
        stream.exceptions(std::ios::badbit|std::ios::failbit);
        auto end=stream.tellg();
        require(end>0,"Empty SfM table "+path.string());
        copied.resize(static_cast<size_t>(end));
        stream.seekg(0);
        stream.read(reinterpret_cast<char*>(copied.data()),copied.size());
    }
    const unsigned char* data()const{return map_?map_:copied.data();}
    size_t size()const{return map_?bytes_:copied.size();}
    void clear(){
        if(map_){::munmap(const_cast<unsigned char*>(map_),bytes_);map_=nullptr;bytes_=0;}
        vector<unsigned char>().swap(copied);
    }
    ~SparseFile(){clear();}
};
