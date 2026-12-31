// Optional audit product. The diagnostic is a copy of the stereo maps
// after camera consistency checks and virtual-view corrections. Keep the
// packed representation so even a 1.6 Gpixel capture fits in a single file.
static void save_stereo(const Scene& s,const Depth& d,const Options& o,Record& rec){
    Timer t;
    const size_t batch=1u<<22;
    static_assert(sizeof(Camera)==19*sizeof(float));
    std::ofstream f(o.out/"stereo.bin",std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    const int32_t header[8]={1,s.n(),s.w,s.h,d.w,d.h,d.step,d.packed?2:(d.conf.n?1:0)};
    f.write(reinterpret_cast<const char*>(header),sizeof(header));
    f.write(reinterpret_cast<const char*>(s.cams.data()),s.n()*sizeof(Camera));
    vector<float> buf(std::min(batch,d.z.n));
    for(const auto* a:{&d.z,&d.conf}){
        if(a==&d.conf && d.packed)break;
        for(size_t i=0;i<a->n;i+=batch){
            size_t nb=std::min(buf.size(),a->n-i)*sizeof(float);
            GPU(cudaMemcpy(buf.data(),a->p+i,nb,cudaMemcpyDeviceToHost));
            f.write(reinterpret_cast<char*>(buf.data()),nb);
        }
    }
    f.close();
    rec.stage("save_stereo",t);
}
