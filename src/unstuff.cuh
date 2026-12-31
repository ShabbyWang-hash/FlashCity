namespace entropy {
// Each warp handles one input stripe. Count the bytes that are not JPEG
// stuffing, then give every stripe a nonoverlapping range in the bitstream.
// Prefix sums are local to a photograph. Emit words in the order consumed
// by the entropy decoder to avoid another full device pass.
constexpr int stripe_bytes=512;
template<bool emit>
__global__ void unpack_scans(const u8* source,u8* packed,const int2* scan,int stride,
                             unsigned* offsets,int stripes,const int* lengths,u32* status){
    int view=blockIdx.y,lane=threadIdx.x&31;
    int k=blockIdx.x*8+(threadIdx.x/32);
    if(k>=stripes)return;
    int start=k*stripe_bytes,n=scan[view].y;
    int pos=emit?offsets[view*stripes+k]:0;
    if(start>=n){
        if(!emit)offsets[view*stripes+k]=0;
        return;
    }
    const u8* in=source+size_t(view)*stride+scan[view].x;
    u8* dest=packed+size_t(view)*stride;
    bool bad=false;
    #pragma unroll 4
    for(int b=0;b<stripe_bytes;b+=32){
        int i=start+b+lane;
        bool stuffing=i>0 && i<n && in[i-1]==255;
        unsigned mask=__ballot_sync(0xffffffff,i<n && !stuffing);
        if(emit && i<n){
            u8 value=in[i];
            if(stuffing)bad|=value!=0;
            else{
                int at=pos+__popc(mask&((1u<<lane)-1));
                dest[at^3]=value;
                bad|=i==n-1 && value==255;
            }
        }
        pos+=__popc(mask);
    }
    if(emit){
        if(!k && lane<12)dest[(lengths[view]+lane)^3]=255;
        if(bad)atomicOr(status+1,4u);
    }else if(!lane)offsets[view*stripes+k]=pos;
}
__global__ void allocation(unsigned* offsets,int stripes,int* lengths){
    using Scan=cub::BlockScan<unsigned,256>;
    __shared__ typename Scan::TempStorage shared;
    unsigned first=blockIdx.x*stripes,prior=0;
    for(int base=0;base<stripes;base+=256){
        unsigned idx=base+threadIdx.x;
        unsigned size=idx<stripes?offsets[first+idx]:0,pos,total;
        Scan(shared).ExclusiveSum(size,pos,total);
        if(idx<stripes)offsets[first+idx]=prior+pos;
        __syncthreads();
        prior+=total;
    }
    if(!threadIdx.x)lengths[blockIdx.x]=prior;
}
struct Conveyor {
    cudaStream_t upload=nullptr;
    cudaEvent_t consumed=nullptr;
    void create(){
        GPU(cudaStreamCreateWithFlags(&upload,cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming));
    }
    ~Conveyor(){
        if(upload){cudaStreamSynchronize(upload);cudaStreamDestroy(upload);}
        if(consumed)cudaEventDestroy(consumed);
    }
};
}
