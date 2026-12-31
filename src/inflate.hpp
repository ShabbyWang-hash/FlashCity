#pragma once
#include "core.hpp"
#include <dlfcn.h>

// Optional system library. The normal JPEG and libpng paths never require it.
// Load the stable C ABI without altering the system or shipping a codec.
class Inflate {
    struct State;
    void* lib=nullptr;
    State* (*create)()=nullptr;
    void (*dispose)(State*)=nullptr;
    int (*decompress)(State*,const void*,size_t,void*,size_t,size_t*)=nullptr;
    uint32_t (*crc)(uint32_t,const void*,size_t)=nullptr;
    State* state=nullptr;
    vector<unsigned char> compressed;
    static uint32_t be(const unsigned char* b){
        return (uint32_t(b[0])<<24)|(uint32_t(b[1])<<16)|(uint32_t(b[2])<<8)|b[3];
    }
    template<class T> void symbol(T& fn,const char* name){
        fn=reinterpret_cast<T>(dlsym(lib,name));
        require(fn!=nullptr,"Missing libdeflate symbol "+string(name));
    }
    void open(){
        if(state)return;
        if(!lib)lib=dlopen("libdeflate.so.0",RTLD_NOW|RTLD_LOCAL);
        require(lib!=nullptr,"--fast-png requires libdeflate.so.0");
        symbol(create,"libdeflate_alloc_decompressor");
        symbol(dispose,"libdeflate_free_decompressor");
        symbol(decompress,"libdeflate_zlib_decompress");
        symbol(crc,"libdeflate_crc32");
        state=create();
        require(state!=nullptr,"Cannot allocate decompressor");
    }
public:
    ~Inflate(){if(state)dispose(state);if(lib)dlclose(lib);}
    const vector<unsigned char>& payload(const vector<unsigned char>& buf,int w,int h){
        open();
        auto p=buf.data();
        // This fast path accepts a strict subset: 8-bit RGBA without ancillary
        // chunks or interlace. Compact output also requires opaque alpha.
        require(buf.size()>=45 && be(p+8)==13 && !std::memcmp(p+12,"IHDR",4) &&
            be(p+16)==uint32_t(w) && be(p+20)==uint32_t(h) &&
            p[24]==8 && p[25]==6 && p[26]==0 && p[27]==0 && p[28]==0,
            "Unsupported --fast-png header. Use standard decoding.");
        compressed.clear();compressed.reserve(buf.size());
        bool done=false;
        for(size_t i=8;i+12<=buf.size();){
            size_t n=be(p+i);
            require(n<=buf.size()-i-12 && crc(0,p+i+4,n+4)==be(p+i+8+n),"PNG length or CRC error");
            if(i>8){
                if(std::memcmp(p+i+4,"IEND",4)==0){
                    done=n==0 && i+12==buf.size();break;
                }
                require(!std::memcmp(p+i+4,"IDAT",4),"Unsupported PNG chunk. Use standard decoding.");
                compressed.insert(compressed.end(),p+i+8,p+i+8+n);
            }
            i+=12+n;
        }
        require(done && !compressed.empty(),"Invalid PNG ending");
        return compressed;
    }
    void unpack(const vector<unsigned char>& buf,unsigned char* data,size_t bytes,int w,int h){
        payload(buf,w,h);
        size_t written=0;
        require(decompress(state,compressed.data(),compressed.size(),data,bytes,&written)==0 &&
            written==bytes,"Bad PNG data stream");
    }
};
