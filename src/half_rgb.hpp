#pragma once
// Decode only the colour channels and reproduce PIL.Image.resize((round(w/2),
// round(h/2))) on each channel. Filtering is separable with saturation between
// passes. In particular, an RGBA input is never resampled premultiplied.
#include "core.hpp"
#include <png.h>
#include <turbojpeg.h>

namespace half_rgb {
using byte=unsigned char;
inline int dim(int n){return n/2+((n&3)==3);}
constexpr int shift=22, half=1<<(shift-1);
inline double basis(double x){
    x=std::abs(x);
    return x<1.0?((1.5*x-2.5)*x*x+1.0):x<2.0?(-.5*((x-5.0)*x+8.0)*x+2.0):0.0;
}
// A fixed sample budget can reduce very large inputs by up to 8×.
constexpr int taps=36;
struct Stencil { int lo,n,c[taps]{}; };
inline vector<Stencil> kernel(int full,int out){
    double step=double(full)/out;
    vector<Stencil> f(out);
    for(int i=0;i<out;i++){
        auto& k=f[i];
        double x=(i+.5)*step;
        k.lo=std::max(0,int(x-2*step+.5));
        k.n=std::min(full,int(x+2*step+.5))-k.lo;
        require(k.n>0&&k.n<=taps,"Unsupported color filter support");
        double coeff[taps],sum=0;
        for(int j=0;j<k.n;j++)sum+=(coeff[j]=basis((k.lo+j-x+.5)*(1./step)));
        for(int j=0;j<k.n;j++)k.c[j]=int(std::round((coeff[j]/sum)*(1<<shift)));
    }
    return f;
}
inline byte sat(int v){return byte(std::min(255,std::max(0,v>>shift)));}
struct Reader {
    const int iw,ih,w,h;
    vector<Stencil> kx,ky;
    vector<byte> pixels,temp;
    tjhandle decoder;
    Reader(int iw,int ih,int target_w=0,int target_h=0):iw(iw),ih(ih),
        w(target_w?target_w:dim(iw)),h(target_h?target_h:dim(ih)),kx(kernel(iw,w)),ky(kernel(ih,h)),
        pixels(size_t(iw)*ih*4),temp(size_t(w)*ih*3),decoder(tjInitDecompress()){}
    Reader(const Reader&)=delete;
    ~Reader(){if(decoder)tjDestroy(decoder);}
    void decode(const vector<byte>& src,byte* dst,bool full=false) {
        if(src.size()>=8 && png_sig_cmp(src.data(),0,8)==0){
            png_image p{};
            p.version=PNG_IMAGE_VERSION;
            require(png_image_begin_read_from_memory(&p,src.data(),src.size())!=0,"PNG header");
            if(p.width!=unsigned(iw)||p.height!=unsigned(ih)){png_image_free(&p);throw std::runtime_error("PNG size");}
            p.format=PNG_FORMAT_RGBA;
            int valid=png_image_finish_read(&p,nullptr,pixels.data(),0,nullptr);
            png_image_free(&p);require(valid,"PNG decode");
        }else{
            int x,y,sub,cs;
            require(decoder && tjDecompressHeader3(decoder,src.data(),src.size(),&x,&y,&sub,&cs)==0
                && x==iw && y==ih && cs==TJCS_YCbCr,"JPEG header");
            require(!tjDecompress2(decoder,src.data(),src.size(),pixels.data(),iw,0,ih,TJPF_RGBX,TJFLAG_ACCURATEDCT),"JPEG decode");
        }
        if(full){
            // Retain straight, unpremultiplied color. The fourth lane of
            // RGBA and RGBX never enters any matching or estimation routine.
            #pragma omp simd
            for(int i=0;i<iw*ih;++i){
                dst[3*i]=pixels[4*i]; dst[3*i+1]=pixels[4*i+1];dst[3*i+2]=pixels[4*i+2];
            }
            return;
        }
        for(int y=0;y<ih;y++){
            const byte* row=pixels.data()+size_t(y)*iw*4;
            byte* out=temp.data()+size_t(y)*w*3;
            for(int x=0;x<w;x++){
                auto& k=kx[x];
                auto p=row+4*k.lo;
                int r=half,g=half,b=half;
                #if defined(__GNUC__) && !defined(__CUDACC__)
                #pragma GCC unroll 10
                #endif
                for(int j=0;j<k.n;j++){
                    r+=p[4*j]*k.c[j];g+=p[4*j+1]*k.c[j];b+=p[4*j+2]*k.c[j];
                }
                out[3*x]=sat(r);out[3*x+1]=sat(g);out[3*x+2]=sat(b);
            }
        }
        for(int y=0;y<h;y++){
            auto& k=ky[y];
            const int pitch=w*3;
            const byte* row=temp.data()+size_t(k.lo)*pitch;
            byte* out=dst+size_t(y)*pitch;
            #pragma omp simd
            for(int i=0;i<pitch;i++){
                int v=half;
                #if defined(__GNUC__) && !defined(__CUDACC__)
                #pragma GCC unroll 10
                #endif
                for(int j=0;j<k.n;j++)v+=row[i+j*pitch]*k.c[j];
                out[i]=sat(v);
            }
        }
    }
};
}
