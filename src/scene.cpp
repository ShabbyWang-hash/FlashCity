#include "device.cuh"
#include "sparse_file.hpp"
#include "keypatch.hpp"
#include "plane_ties.hpp"
#include "inflate.hpp"
#include "jpeg.hpp"
#include "pose.hpp"
#include "ray_graph.hpp"
#include "refit.hpp"
#include <turbojpeg.h>
#include <png.h>
#include <omp.h>
#include <set>
#include <climits>
#include <future>
#include "half_rgb.hpp"
#include "focus.hpp"

namespace {
struct File {
    std::ifstream f;
    explicit File(const fs::path &p):f(p,std::ios::binary) {
        require(f.good(), "Cannot open "+p.string());
        f.exceptions(std::ios::badbit | std::ios::failbit);
    }
    template<class T> T read() {
        T val; f.read(reinterpret_cast<char*>(&val),sizeof(T)); return val;
    }
    V xyz() { return {float(read<double>()),float(read<double>()),float(read<double>())}; }
};
struct Photo {int id, model; string name; Camera cam; uint64_t data=0,nobs=0;};
struct Intr {int w,h;double fx,fy,cx,cy;};
void rotation(Camera& c, double w, double x, double y, double z) {
    c.rx={float(1-2*(y*y+z*z)),float(2*(x*y-w*z)),float(2*(x*z+w*y))};
    c.ry={float(2*(x*y+w*z)),float(1-2*(x*x+z*z)),float(2*(y*z-w*x))};
    c.rz={float(2*(x*z-w*y)),float(2*(y*z+w*x)),float(1-2*(x*x+y*y))};
    c.center=c.unrotate(c.t)*(-1.f);
}
vector<unsigned char> bytes(const fs::path& p) {
    File b(p);
    b.f.seekg(0,std::ios::end);
    size_t n=b.f.tellg();
    b.f.seekg(0);
    vector<unsigned char> buf(n);
    b.f.read(reinterpret_cast<char*>(buf.data()),n);
    return buf;
}
bool is_png(const vector<unsigned char>& bytes) {
    return bytes.size()>=8 && png_sig_cmp(bytes.data(),0,8)==0;
}
struct Png {
    png_image img{};
    Png(const vector<unsigned char>& buf){
        img.version=PNG_IMAGE_VERSION;
        require(png_image_begin_read_from_memory(&img,buf.data(),buf.size())!=0,"Invalid PNG header");
    }
    ~Png(){png_image_free(&img);}
    void decode(unsigned char* p,int nc){
        img.format=nc==3?PNG_FORMAT_RGB:PNG_FORMAT_GRAY;
        png_color black{0,0,0};
        require(png_image_finish_read(&img,&black,p,0,nullptr)!=0,"Failed to read PNG");
    }
};
struct Cursor {
    const unsigned char *p,*end;
    template<class T> T read() {
        if (end-p<int(sizeof(T))) throw std::runtime_error("Truncated points3D.bin");
        T v; std::memcpy(&v,p,sizeof(T)); p+=sizeof(T); return v;
    }
};
float quantile(vector<float>& a,float q) {
    if(a.empty()) return 0;
    auto at=a.begin()+size_t((a.size()-1)*q);
    std::nth_element(a.begin(),at,a.end());return *at;
}
#include "tracks.hpp"
#include "trackwarp.hpp"
#include "track_adjust.hpp"
}
// Scale within the JPEG inverse transform first. The source is padded
// to whole transform blocks, so the final area filter uses the nominal
// fractional image extent, not the padded dimensions of the decode.
static void resize_plan(Scene& s,const Options& o,bool png,int count){
    s.original_w=s.decode_w=s.w;
    s.original_h=s.decode_h=s.h;
    require(s.w>=8 && s.h>=8 && size_t(s.w)*s.h<=size_t(INT_MAX)/4,"Unsupported photograph dimensions");
    if(o.raw_full && (o.photo_mp||o.photo_scale<1.f)){
        double factor=o.photo_scale;
        if(o.photo_mp)factor=std::min(factor,std::sqrt((o.photo_mp*1000000.)/(double(s.w)*s.h*count)));
        factor=std::max(.125,factor);
        s.w=int(std::round(s.w*factor));s.h=int(std::round(s.h*factor));return;
    }
    if(o.raw_half){
        s.w=half_rgb::dim(s.w);s.h=half_rgb::dim(s.h);return;
    }
    if(!o.width)return;
    require(o.width>=8 && o.width<=s.original_w,"Invalid target width");
    s.w=o.width;
    s.h=o.height?o.height:int((int64_t(s.original_h)*s.w+s.original_w-1)/s.original_w);
    require(s.h>=8 && s.h<=s.original_h,"Invalid target height");
    if(o.gpu_jpeg || (o.auto_jpeg && !png)){
        require(!png,"--gpu-jpeg requires JPEG files");
        return;
    }
    if(!png){
        int n=0,best=9;
        auto factors=tjGetScalingFactors(&n);
        for(int i=0;i<n;++i){
            int num=8*factors[i].num,den=factors[i].denom;
            if(num%den)continue;
            int k=num/den;
            if(k>8 || k>=best || (o.jpeg_eighths&&o.jpeg_eighths!=k))continue;
            if((int64_t(s.original_w)*k+7)/8>=s.w && (int64_t(s.original_h)*k+7)/8>=s.h)best=k;
        }
        require(best<=8,"Unsupported JPEG scaling ratio. Omit --jpeg-eighths.");
        s.eighths=best;
        s.decode_w=int((int64_t(s.original_w)*best+7)/8);
        s.decode_h=int((int64_t(s.original_h)*best+7)/8);
    }else require(!o.jpeg_eighths,"--jpeg-eighths requires JPEG inputs");
}
Scene load_scene(Options& o,const std::function<void(const Scene&)>& on_views) {
    auto dir=o.input/"sparse"/"0";
    Scene s;
    std::map<int,Intr> ks;
    File intr(dir/"cameras.bin");
    auto nk=intr.read<uint64_t>();
    require(nk>0 && nk<=65535,"Unsupported count of camera intrinsics");
    for(uint64_t i=0;i<nk;++i) {
        int id=intr.read<int>(), model=intr.read<int>();
        require(model==0 || model==1,"COLMAP cameras must be undistorted PINHOLE or SIMPLE_PINHOLE");
        Intr k;
        auto width=intr.read<uint64_t>(),height=intr.read<uint64_t>();
        require(width>0 && height>0 && width<=INT_MAX && height<=INT_MAX,"Invalid calibrated dimensions");
        k.w=int(width); k.h=int(height);
        k.fx=intr.read<double>(); k.fy=model==0?k.fx:intr.read<double>();
        k.cx=intr.read<double>(); k.cy=intr.read<double>();
        require(k.fx>0 && k.fy>0 && std::isfinite(k.fx+k.fy) && std::isfinite(k.cx) && std::isfinite(k.cy),
                "Invalid focal length or principal point");
        require(ks.emplace(id,k).second,"Duplicate camera ID");
    }
    File imgs(dir/"images.bin");
    auto count=imgs.read<uint64_t>();
    require(count>1 && count<=65535,"COLMAP model must have 2..65535 image records");
    auto file_size=fs::file_size(dir/"images.bin");
    std::set<string> seen;
    vector<Photo> photos;
    for(uint64_t i=0;i<count;++i) {
        Photo p;
        p.id=imgs.read<int>();
        auto q=imgs.read<std::array<double,4>>();
        p.cam.t=imgs.xyz();
        double len=std::inner_product(q.begin(),q.end(),q.begin(),0.);
        require(std::isfinite(p.cam.t.norm2()) && std::abs(len-1.)<.001,"Invalid COLMAP camera pose");
        rotation(p.cam,q[0],q[1],q[2],q[3]);
        p.model=imgs.read<int>();
        for(;;) {
            char ch=imgs.read<char>();
            if(!ch)break;
            require(p.name.size()<4096 && ch!='\n' && ch!='\r',"Unsupported COLMAP image name");
            p.name.push_back(ch);
        }
        require(p.id>=0 && !p.name.empty() && !fs::path(p.name).is_absolute() &&
             seen.insert(p.name).second,"Invalid or repeated image name");
        for(const auto& part:fs::path(p.name))require(part!="..","Parent reference in COLMAP image name");
        require(ks.count(p.model)>0,"Missing camera intrinsics");
        uint64_t n=imgs.read<uint64_t>();
        auto pos=uint64_t(imgs.f.tellg());
        require(pos<=file_size && n<=(file_size-pos)/24,"Truncated images.bin");
        p.data=pos;p.nobs=n;
        imgs.f.seekg(std::streamoff(24*n),std::ios::cur);
        photos.push_back(p);
    }
    std::sort(photos.begin(),photos.end(),[](auto& a,auto& b){return a.id<b.id;});
    // Matches MetroGS's experiment split by sorted image ID, before loading pixels.
    vector<int> index;
    int maxid=photos.empty()?0:photos.back().id;
    require(maxid>0 && maxid<100000000, "Unsupported image IDs");
    index.resize(maxid+1,-1);
    for(size_t i=0;i<photos.size();++i) {
        require(i==0 || photos[i-1].id!=photos[i].id,"Duplicate image ID");
        if(o.hold && i%o.hold==0){ ++s.held; continue; }
        auto& p=photos[i];
        require(p.id>=0 && index.at(p.id)==-1,"Duplicate image ID");
        Intr k=ks.at(p.model);
        if(s.w==0) {
            auto img=bytes(o.input/o.images/p.name);
            if(is_png(img)) {
                Png png(img);s.w=png.img.width;s.h=png.img.height;
            }else{
                auto tj=tjInitDecompress(); int subsamp,cspace;
                int ok=tjDecompressHeader3(tj,img.data(),img.size(),&s.w,&s.h,&subsamp,&cspace);
                tjDestroy(tj); require(!ok,"Invalid first JPEG");
            }
            resize_plan(s,o,is_png(img),int(photos.size()));
        }
        require(s.w>=8 && s.h>=8 && size_t(s.w)*s.h<=size_t(INT_MAX)/4,"Unsupported photograph dimensions");
        Camera c=p.cam;
        c.fx=float(k.fx*s.w/k.w); c.fy=float(k.fy*s.h/k.h);
        c.cx=float((k.cx+o.shift_x)*s.w/k.w); c.cy=float((k.cy+o.shift_y)*s.h/k.h);
        require(c.fx>0 && c.fy>0 && std::isfinite(c.fx+c.fy) && std::isfinite(c.cx) && std::isfinite(c.cy),
            "Intrinsics out of range at input resolution");
        index[p.id]=s.n();
        s.names.push_back(p.name);
        s.cams.push_back(c);
    }
    if(o.camera_budget>0 || o.view_fraction<1.f)select_cameras(s,index,o);
    // The research-only directional priors require an axis. The ray
    // graph and its local plane proposals have no such dependency.
    if(o.gravity||o.ground||o.bridge||o.complete){
        // For gimbal-stabilized aerial cameras the horizontal image axes
        // span the horizontal plane. Estimate its normal by robust iteration.
        V up{};
        for(auto& c:s.cams) up=up-c.rz;
        up=up.unit();
        for(int iter=0;iter<40;++iter){
            V delta{}; float sum=0;
            for(auto& c:s.cams){
                float err=c.rx.dot(up);
                float weight=iter<12?1.f:1.f/(1+400*err*err);
                delta=delta+c.rx*(weight*err);sum+=weight;
            }
            up=(up-delta*(1.f/std::max(1.f,sum))).unit();
        }
        s.up=up;
    }
    const int n=s.n();
    if(o.ray_graph){
        // Treat the validation budget as an upper bound on distinct peers.
        // The reference itself cannot be a geometric witness.
        o.ncheck=std::min(o.ncheck,n-1);
        o.vote_budget=std::min(o.ncheck,o.vote_budget);
    }
    require(n>o.ncheck && o.nsrc<=o.ncheck,"Too few views for requested graph");
    bool have=true;
    if(o.ray_graph){
        ray_graph::scale(s,o);
        auto path=dir/"points3D.bin";
        have=fs::exists(path);
        if(have){
            File records(path);
            have=records.read<uint64_t>()>0;
            require(have||fs::file_size(path)==8,"Trailing data in empty point table");
        }
        require(!have||!o.compact,"Compact RGB buffers do not support a nonzero sensor warp");
    }
    if(on_views)on_views(s);
    if(o.cal_iterations){
        if(have&&o.refit)s.prior_cams=s.cams;
        if(have)tracks_lsq::calibrate(s,o,ks,photos,index,dir);
    }
    else if(o.film_weight)estimate_film(s,o,ks,photos,index,dir);
    s.offsets.resize(n+1);
    if(o.ray_graph && !have)ray_graph::no_tracks(s,o);
    else if(o.focus_units){
        Options scaled=o;scaled.hint=focus_distance(s);
        pose_graph(s,scaled);
    }else if(o.pose_only)pose_graph(s,o);
    else read_tracks(s,o,index,dir/"points3D.bin",photos,ks);
    return s;
}
void print_scene(const Scene& s,const Options& o) {
    fs::create_directories(o.out);
    std::ofstream names(o.out/"views.txt"), diag(o.out/"graph.tsv");
    names.exceptions(std::ios::failbit|std::ios::badbit);diag.exceptions(std::ios::failbit|std::ios::badbit);
    std::printf("train %d held %d image %dx%d fx=%.3f fy=%.3f\n",s.n(),s.held,s.w,s.h,s.cams[0].fx,s.cams[0].fy);
    if(s.skipped)std::printf("Unused training views %d\n",s.skipped);
    vector<float> counts,medians=s.median, depth;
    size_t below=0;
    for(int i=0;i<s.n();++i) {
        auto& c=s.cams[i];
        counts.push_back((s.offsets[i+1]-s.offsets[i]));
        names<<s.names[i]<<"\n";
        diag<<i<<'\t'<<(s.offsets[i+1]-s.offsets[i])<<'\t'<<s.median[i]<<'\t'<<c.center.x<<'\t'<<c.center.y<<'\t'<<c.center.z;
        for(int j=0;j<o.ncheck;++j)diag<<'\t'<<s.sources[i*o.ncheck+j];
        diag<<'\n';
        for(int j=s.offsets[i];j<s.offsets[i+1];++j){depth.push_back(s.seeds[j].z);below+=s.seeds[j].z<o.zmax;}
    }
    std::printf("SfM train observations %zu below zmax %.1f%%\n",depth.size(),100.0*below/std::max(size_t(1),depth.size()));
    for(float p:{.01f,.1f,.5f,.9f,.99f})
        std::printf("q%.2f seeds %.0f view-median %.3f all-z %.3f\n",p,quantile(counts,p),quantile(medians,p),quantile(depth,p));
}
namespace {
struct Stream {
    cudaStream_t stream=nullptr;
    ~Stream(){if(stream)cudaStreamDestroy(stream);}
};
struct Pinned {
    unsigned char* p=nullptr;
    ~Pinned(){if(p)cudaFreeHost(p);}
};
void read_images(const Scene& s,const Options& o,unsigned char* pixels,int channels,unsigned char* target) {
    size_t stride=size_t(s.w)*s.h*channels;
    int jobs=std::min(o.threads,s.n());
    const int slots=jobs*o.queue;
    const int buffers=o.queue+1;
    vector<Stream> streams(slots);
    Pinned pages;
    Gpu<unsigned char> temp,filtered;
    Gpu<int> bad;
    const size_t bytes_in=o.width?size_t(s.decode_w)*s.decode_h*channels:o.fast_png?size_t(4*s.w+1)*s.h:o.jpeg420?size_t(6)*ceildiv(s.w,2)*ceildiv(s.h,2):stride;
    if(o.jpeg420||o.width)filtered.resize(bytes_in*slots);
    if(o.fast_png){
        require(target && channels==3 && s.h<=4096,"--fast-png requires RGB and height <=4096");
        filtered.resize(bytes_in*slots);bad.resize(1);bad.zero();
    }
    size_t small=size_t(ceildiv(s.w,2))*ceildiv(s.h,2)*channels;
    if(o.compact&&!o.merge_png)temp.resize(stride*slots);
    if(target){
        GPU(cudaMallocHost(&pages.p,size_t(buffers)*jobs*bytes_in));
        pixels=pages.p;
        for(auto& x:streams)GPU(cudaStreamCreateWithFlags(&x.stream,cudaStreamNonBlocking));
    }
    string error;
    if(o.foreground){
        require(o.raw_full&&s.original_w==s.w&&s.original_h==s.h,"Alpha needs original pixels");
        o.foreground->resize(size_t(s.w)*s.h*s.n());
    }
    double read_time=0,decode_time=0,wait_time=0,enqueue_time=0;
    #pragma omp parallel num_threads(jobs) reduction(+:read_time,decode_time,wait_time,enqueue_time)
    {
        auto tj=tjInitDecompress();
        Inflate inflate;
        std::unique_ptr<half_rgb::Reader> half;
        if(!o.sub_png && (o.raw_half||o.raw_full))half.reset(new half_rgb::Reader(s.original_w,s.original_h,s.w,s.h));
        const int worker=omp_get_thread_num();
        int turn=0;
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s.n();++i) {
            try {
                Timer part;
                auto buf=bytes(o.input/o.images/s.names[i]);
                if(o.io_stats){read_time+=part.elapsed();part=Timer{};}
                // Keep one extra host buffer. The previous iteration drained
                // the stream that last used this buffer, so the CPU can
                // decode now without waiting for the next device slot.
                int buffer=turn%buffers;
                int slot=worker*o.queue+turn%o.queue;
                auto dst=pixels+size_t(target?buffers*worker+buffer:i)*bytes_in;
                if(half){
                    half->decode(buf,dst,s.original_w==s.w && s.original_h==s.h);
                    if(o.foreground){
                        require(is_png(buf)&&buf.size()>26&&buf[25]==6,"--fuse-alpha expects RGBA PNG input");
                        auto alpha=o.foreground->data()+size_t(s.w)*s.h*i;
                        #pragma omp simd
                        for(int j=0;j<s.w*s.h;++j)alpha[j]=half->pixels[4*j+3];
                    }
                }else if(o.fast_png) {
                    require(is_png(buf),"--fast-png requires PNG inputs");
                    inflate.unpack(buf,dst,bytes_in,s.w,s.h);
                }else if(is_png(buf)){
                    require(!o.jpeg420,"--jpeg420 requires 4:2:0 JPEG files");
                    Png png(buf);
                    require(int(png.img.width)==s.original_w && int(png.img.height)==s.original_h && s.eighths==8,"PNG dimensions mismatch "+s.names[i]);
                    png.decode(dst,channels);
                }else{
                    int w,h,sub,cs;
                    require(!tjDecompressHeader3(tj,buf.data(),buf.size(),&w,&h,&sub,&cs) && w==s.original_w && h==s.original_h,
                            "JPEG dimensions/format mismatch "+s.names[i]);
                    if(o.jpeg420) {
                        require(sub==TJSAMP_420 && cs==TJCS_YCbCr,"--jpeg420 requires 4:2:0 YCbCr JPEGs");
                        require(!tjDecompressToYUV2(tj,buf.data(),buf.size(),dst,w,1,h,0),
                                "JPEG YUV decode failed "+s.names[i]);
                    }else require(!tjDecompress2(tj,buf.data(),buf.size(),dst,s.decode_w,0,s.decode_h,channels==1?TJPF_GRAY:TJPF_RGB,TJFLAG_FASTUPSAMPLE),
                            "JPEG decode failed "+s.names[i]);
                }
                if(o.io_stats){decode_time+=part.elapsed();part=Timer{};}
                if(target) {
                    auto st=streams[slot].stream;
                    GPU(cudaStreamSynchronize(st));
                    if(o.io_stats){wait_time+=part.elapsed();part=Timer{};}
                    auto raw=o.merge_png?target+small*i:o.compact?temp.p+stride*slot:target+size_t(i)*stride;
                    auto upload=(o.fast_png||o.jpeg420||o.width)?filtered.p+bytes_in*slot:raw;
                    GPU(cudaMemcpyAsync(upload,dst,bytes_in,cudaMemcpyHostToDevice,st));
                    if(o.width)area_resize(upload,raw,s.decode_w,s.decode_h,s.w,s.h,
                        s.original_w*(s.eighths*.125f)/s.w,s.original_h*(s.eighths*.125f)/s.h,channels,st);
                    if(o.sub_png)sub_rgb(upload,raw,bytes_in,s.w,s.h,1,bad.p,st);
                    else if(o.fast_png)unfilter_png(upload,raw,s.w,s.h,bad.p,st,o.merge_png);
                    if(o.jpeg420)yuv420_to_rgb(upload,raw,s.w,s.h,st);
                    if(o.compact&&!o.merge_png)shrink_rgb(raw,target+small*i,s.w,s.h,channels,st);
                    ++turn;
                    if(o.io_stats)enqueue_time+=part.elapsed();
                }
            } catch(const std::exception& e) {
                #pragma omp critical
                error=e.what();
            }
        }
        tjDestroy(tj);
    }
    if(target)for(auto& st:streams)GPU(cudaStreamSynchronize(st.stream));
    require(error.empty(),error);
    if(o.io_stats)std::printf("io_worker_seconds files %.6f decode %.6f wait %.6f enqueue %.6f\n",read_time,decode_time,wait_time,enqueue_time);
    if(o.fast_png)require(bad.at(0)==0,"--fast-png requires opaque RGBA and valid filter bytes");
}
}
void decode(const Scene& s,const Options& o,unsigned char* pixels,int channels){
    read_images(s,o,pixels,channels,nullptr);
}
// The driver can spend a material part of a fresh process bringing up
// CUDA. Start useful CPU work as soon as the eligible view names are known.
// Use normal host memory so allocating the buffers has no CUDA dependency.
void preload_photos(Scene& s,const Options& o){
    Timer elapsed;
    int jobs=std::min(o.threads,s.n());
    size_t pitch=size_t(4*s.w+1)*s.h;
    if(o.sub_png){
        require(s.n()>0 && s.h<=4096 && pitch*s.n()<=size_t(3)<<30,"Excessive PNG prefetch");
        s.filtered_png.reset(new unsigned char[pitch*s.n()]);
    }else s.jpeg_files.resize(s.n());
    string error;
    size_t input=0;
    #pragma omp parallel num_threads(jobs) reduction(+:input)
    {
        Inflate inflate;
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s.n();i++){
            try{
                auto buf=bytes(o.input/o.images/s.names[i]);
                input+=buf.size();
                if(o.sub_png){
                    require(is_png(buf),"Expected a benchmark PNG");
                    inflate.unpack(buf,s.filtered_png.get()+pitch*i,pitch,s.w,s.h);
                }else{
                    require(buf.size()>2 && buf[0]==255 && buf[1]==216 && buf.size()<=(128u<<20),
                        "Unexpected JPEG size or signature");
                    s.jpeg_files[i]=std::move(buf);
                }
            }catch(const std::exception& e){
                #pragma omp critical
                error=e.what();
            }
        }
    }
    require(error.empty(),error);
    if(o.io_stats)std::printf("preload files %d bytes %zu threads %d seconds %.6f\n",s.n(),input,jobs,elapsed.elapsed());
}
int stream_images(const Scene& s,const Options& o,unsigned char* device,int channels){
    if(o.gpu_jpeg || o.auto_jpeg){
        Options jpeg=o;
        if(!jpeg.gpu_jpeg)jpeg.gpu_jpeg=std::clamp(480000000/(s.original_w*s.original_h),1,48);
        if(gpu_jpeg(s,jpeg,device))return std::min(jpeg.gpu_jpeg,s.n());
    }
    if(s.filtered_png){
        Timer upload;
        int batch=std::min(s.n(),o.preload);
        size_t pitch=size_t(4*s.w+1)*s.h,stride=size_t(3*s.w)*s.h;
        Gpu<unsigned char> buf(pitch*batch);
        Gpu<int> bad(1);bad.zero();
        for(int i=0;i<s.n();i+=batch){
            int count=std::min(batch,s.n()-i);
            GPU(cudaMemcpy(buf.p,s.filtered_png.get()+pitch*i,pitch*count,cudaMemcpyHostToDevice));
            sub_rgb(buf.p,device+stride*i,pitch,s.w,s.h,count,bad.p,nullptr);
        }
        require(bad.at(0)==0,"Invalid PNG row filter");
        if(o.io_stats)std::printf("preload_png transfer_prefix_seconds %.6f\n",upload.elapsed());
    }else if(o.gpu_png){
        int count=std::min(s.n(),std::max(1,int(s.n()*o.png_share+.5f)));
        std::future<void> cpu;
        if(count<s.n()){
            cpu=std::async(std::launch::async,[&]{
                GPU(cudaSetDevice(0));
                Scene tail;
                tail.w=s.w;tail.h=s.h;tail.cams.assign(s.cams.begin()+count,s.cams.end());
                tail.original_w=s.original_w;tail.original_h=s.original_h;
                tail.names.assign(s.names.begin()+count,s.names.end());
                Options host=o;host.threads=std::max(1,o.threads-o.png_readers);
                auto output=device+size_t(count)*(o.raw_full?size_t(s.w)*s.h:size_t(ceildiv(s.w,2))*ceildiv(s.h,2))*3;
                read_images(tail,host,nullptr,channels,output);
            });
        }
        gpu_png(s,o,count,device);
        if(cpu.valid())cpu.get();
    }else if(o.nvjpeg)batched_jpeg(s,o,device,channels);
    else read_images(s,o,nullptr,channels,device);
    if(o.audit_png){
        size_t image=size_t(s.w)*s.h*3;
        vector<unsigned char> ref(image*s.n()),decoded(ref.size());
        GPU(cudaMemcpy(decoded.data(),device,decoded.size(),cudaMemcpyDeviceToHost));
        Options slow=o;slow.audit_png=false;slow.fast_png=false;slow.sub_png=false;slow.gpu_png=0;
        read_images(s,slow,ref.data(),channels,nullptr);
        require(decoded==ref,"PNG RGB differs from standard libpng");
        std::printf("PNG_AUDIT verified %d images %zu RGB bytes\n",s.n(),decoded.size());
    }
    return 0;
}
