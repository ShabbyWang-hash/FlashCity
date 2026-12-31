#include "device.cuh"
#include "keypatch.cuh"
#include <iomanip>
#include <sstream>
#include <future>
#include <fcntl.h>
#include <unistd.h>

#include "command.hpp"
#include "scale.hpp"
#include "stereo_dump.cuh"
#include "footprint.cuh"
#include "extent.cuh"
#include "warpfield.cuh"

// Same fusion-time foreground convention as bounded 2DGS extraction.
// The alpha channel never changes a stereo proposal or agreement vote.
__global__ void apply_alpha(float* depth,int w,int h,int step,int iw,int ih,const unsigned char* mask){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,v=blockIdx.z;
    if(x>=w||y>=h)return;
    int u=min(iw-1,x*step+step/2),t=min(ih-1,y*step+step/2);
    if(mask[(v*ih+t)*iw+u]<128)depth[(v*h+y)*w+x]=0;
}
// Only selected training files may be prefetched. Hint failures have no
// effect on the ordinary read, which still validates and decodes every byte.
static void advise_input(const fs::path& path) {
    int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
    if(fd>=0){
        ::posix_fadvise(fd,0,0,POSIX_FADV_WILLNEED);
        ::close(fd);
    }
}
int main(int argc,char** argv) try {
    if(argc==1 || string(argv[1])=="--help" || string(argv[1])=="-h"){
        usage(std::cout);return argc==1?1:0;
    }
    if(string(argv[1])=="--profiles"){
        for(const auto& entry:profiles())std::cout<<entry.first<<' '<<entry.second<<"\n";
        return 0;
    }
    Record rec;
    string preset;
    auto expanded=expand(argc,argv,preset);
    Options o=parse(expanded);
    OutputGuard guard(o.out);
    Timer t;
    cudaDeviceProp prop;
    std::future<cudaError_t> warm;
    if(o.stream && !o.inspect) warm=std::async(std::launch::async,[](){return cudaSetDevice(0);});
    // Once filenames and intrinsics are available the photo stream can run
    // independently while the main thread builds the covisibility graph.
    struct Images {Gpu<unsigned char> pixels;double time;int jpeg;};
    std::future<Images> io;
    std::future<void> ahead;
    if(!o.inspect && o.readahead){
        auto images=o.input/"sparse"/"0"/"images.bin";
        advise_input(images);
    }
    auto on_views=[&](const Scene& s){
        if(!o.overlap||o.inspect)return;
        if(o.readahead)ahead=std::async(std::launch::async,[o,names=s.names]{
            auto dir=o.input/o.images;
            const int lanes=std::min<int>(o.readahead,names.size());
            #pragma omp parallel for num_threads(lanes) schedule(dynamic,2)
            for(int i=0;i<int(names.size());++i)advise_input(dir/names[i]);
        });
        Scene views;views.w=s.w;views.h=s.h;views.names=s.names;views.cams=s.cams;
        views.original_w=s.original_w;views.original_h=s.original_h;
        views.decode_w=s.decode_w;views.decode_h=s.decode_h;views.eighths=s.eighths;
        io=std::async(std::launch::async,[o,f=std::move(views)]() mutable {
            Timer start;
            int step=o.compact?2:1,nc=o.color?3:1;
            size_t n=size_t(ceildiv(f.w,step))*ceildiv(f.h,step)*f.n();
            require(n<2147483647,"Image buffer too large. Use --compact --scale 4.");
            if(o.preload)preload_photos(f,o);
            Gpu<unsigned char> gpu(n*nc);
            int jpeg=stream_images(f,o,gpu.p,nc);
            return Images{std::move(gpu),start.elapsed(),jpeg};
        });
    };
    auto s=load_scene(o,on_views);
    if(o.ray_graph){
        validate_extra(o);
        rec.metric("graph_radius",s.radius);rec.metric("graph_dispersion",s.dispersion);
        rec.metric("graph_seed_count",s.offsets.back());
        rec.metric("graph_peers",o.ncheck);rec.metric("graph_vote_limit",o.vote_budget);
        rec.metric("graph_hint",o.hint);rec.metric("graph_pitch",o.pitch);rec.metric("graph_voxel",o.voxel);
        rec.metric("graph_near",o.zmin);rec.metric("graph_far",o.zmax);
    }
    if(o.ray_spread){extent::resolve(s,o,rec);validate_extra(o);}
    if(o.focus_units){
        float h=s.median.front();
        rec.metric("focus_distance",h);
        o.hint=h;o.zmin*=h;o.zmax*=h;
        o.voxel*=h;o.pitch*=h;o.trunc*=h;o.splat_trunc*=h;
        o.length_unit*=h;
        validate_extra(o);
    }
    if(o.raw_half)rec.metric("original_photo_half_rgb",1);
    if(o.raw_full){
        bool full=s.w==s.original_w && s.h==s.original_h;
        rec.metric(full?"original_photo_full_rgb":"original_photo_scaled_rgb",1);
    }
    if(o.auto_scale){automatic_scale(s,o,rec,argc,argv);validate_extra(o);}
    o.falloff/=o.length_unit*o.length_unit;
    if(o.inspect) {print_scene(s,o);return 0;}
    std::ofstream names(o.out/"views.txt");names.exceptions(std::ios::badbit|std::ios::failbit);for(auto& n:s.names)names<<n<<"\n";names.close();
    rec.metric("pose_only",o.pose_only||(o.ray_graph&&s.offsets.back()==0));rec.metric("load_colmap_s",t.elapsed());t=Timer{};
    rec.metric("views",s.n());rec.metric("held",s.held);rec.metric("width",s.w);rec.metric("height",s.h);
    rec.metric("eligible",s.n()+s.skipped);rec.metric("skipped",s.skipped);
    if(o.width){
        rec.metric("original_width",s.original_w);rec.metric("original_height",s.original_h);
        rec.metric("decode_width",s.decode_w);rec.metric("decode_height",s.decode_h);
        rec.metric("decode_eighths",s.eighths);
    }
    if(warm.valid())GPU(warm.get());
    GPU(cudaGetDeviceProperties(&prop,0));
    std::printf("CUDA %s\n",prop.name);
    Gpu<unsigned char> ready;
    if(io.valid()){
        auto img=io.get();
        if(ahead.valid())ahead.get();
        std::swap(ready.p,img.pixels.p);std::swap(ready.n,img.pixels.n);
        rec.metric("gpu_jpeg_batch",img.jpeg);
        rec.metric("overlapped_decode_s",img.time);
        rec.stage("wait_images",t);
    }
    Data data(s,o);
    std::swap(ready.p,data.rgb.p);std::swap(ready.n,data.rgb.n);
    rec.stage("init_cuda",t);
    Depth depth;
    if(!data.rgb.p) {
        int nc=o.color?3:1;
        size_t count=size_t(data.cw())*data.ch()*s.n()*nc;
        require(count/nc<2147483647,"Image buffer too large. Use --compact --scale 4.");
        if(o.stream) {
            data.rgb.resize(count);
            rec.metric("gpu_jpeg_batch",stream_images(s,o,data.rgb.p,nc));
            rec.stage("stream_images",t);
        } else {
            std::unique_ptr<unsigned char[]> pixels(new unsigned char[count]);
            decode(s,o,pixels.get(),nc);rec.stage("jpeg",t);
            data.rgb.resize(count);data.rgb.upload(pixels.get());
            pixels.reset();rec.stage("upload",t);
        }
    }
    if(s.patch_solve){
        s.patch_solve(s,o,data.rgb.p);
        s.patch_solve=nullptr;
        data.cams.upload(s.cams.data());
        rec.stage("patch_calibration",t);
    }
    if(o.film_weight&&!s.films.empty())filmwarp::run(s,o,data,rec);
    if(o.rectify)rectify(s,data,o,rec);
    match(s,data,depth,o,rec);
    if(o.sample_pixels>=0.f)footprint::resolve(data,depth,s,o,rec);
    if(o.relay)relay(s,data,depth,o,rec);
    if(o.sheet_tile)tile_planes(data,depth,o,rec);
    if(o.bridge)bridge(s,data,depth,o,rec);
    if(o.complete || o.smooth)complete(s,data,depth,o,rec);
    if(o.save_stereo)save_stereo(s,depth,o,rec);
    if(o.foreground){
        t=Timer{};
        require(o.foreground->size()==size_t(s.w)*s.h*s.n(),"Missing original image alpha");
        data.alpha.resize(o.foreground->size());
        data.alpha.upload(o.foreground->data());
        apply_alpha<<<dim3(ceildiv(depth.w,32),ceildiv(depth.h,8),s.n()),dim3(32,8)>>>(
            depth.z.p,depth.w,depth.h,depth.step,s.w,s.h,data.alpha.p);
        sync_gpu();rec.metric("fusion_uses_png_alpha",1);rec.stage("alpha_fusion",t);
    }
    fuse(s,data,depth,o,rec);
    rec.metric("peak_buffers_MiB",high_water.load()/1048576.);
    rec.metric("total_s",rec.overall.elapsed());
    std::ofstream f(o.out/"run.json.tmp");
    f<<std::setprecision(10)<<"{\n  \"gpu\": "<<quoted_json(prop.name)<<",\n  \"mode\": \"images\",\n  \"argv\": [";
    for(int i=0;i<argc;++i)f<<(i?", ":"")<<quoted_json(argv[i]);
    f<<"],\n  \"preset\": "<<quoted_json(preset)<<",\n  \"gs\": "<<quoted_json(o.gs)<<",\n  \"expanded\": [";
    for(size_t i=1;i<expanded.size();++i)f<<(i>1?", ":"")<<quoted_json(expanded[i]);
    f<<"]";
    for(auto& p:rec.values)f<<",\n  "<<std::quoted(p.first)<<": "<<p.second;
    f<<"\n}\n";f.close();require(f.good(),"Error writing metrics");
    fs::rename(o.out/"run.json.tmp",o.out/"run.json");
    return 0;
} catch(const std::exception& e){ std::fprintf(stderr,"Error: %s\n",e.what());return 1; }
