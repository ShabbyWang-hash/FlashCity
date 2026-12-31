// Fixed-point products preserve scheduling independence across tile orders.
// Use a separate mask when a node has no direct support. Blended fills do
// not participate in moment reconstruction.
struct Envelope {
    int x,y,z,s2;
    long long s3;
    __device__ void add(V d,float a,int w){
        x+=rnd(w*32.f*d.x);y+=rnd(w*32.f*d.y);z+=rnd(w*32.f*d.z);
        s2+=rnd(w*48.f*a*a);s3+=rnd(w*64.f*a*a*a);
    }
    __device__ void apply(Field& f,MomentOptions o)const{
        if(f.w<o.strength*512.f||f.w<64)return;
        float inv=1.f/f.w;
        V n=V{float(f.nx),float(f.ny),float(f.nz)}*(inv/16.f);
        V d=V{float(x),float(y),float(z)}*(inv/32.f);
        float a=f.d*(inv/32.f),b=s2*(inv/48.f),c=s3*(inv/64.f);
        float delta=crease::correction({n,b-a*a,n.dot(d)-a,c-3.f*a*b+2.f*a*a*a},o);
        f.d+=rnd(f.w*32.f*delta);
    }
};
