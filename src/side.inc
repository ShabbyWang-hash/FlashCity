// Directional first moment for a nonnegative linear normal kernel.
// The same quantization is used here and for the distance numerator.
struct Side {
    int x,y,z;
    __device__ void add(V normal,float distance,int w){
        float d=w*32.f*distance;
        x+=rnd(d*normal.x);y+=rnd(d*normal.y);z+=rnd(d*normal.z);
    }
    __device__ bool apply(Field& a,const MomentOptions& o)const{
        if(a.w<=0)return false;
        float scale=1.f/(32.f*a.w);
        V n=V{float(a.nx),float(a.ny),float(a.nz)}*(2.f*scale);
        V v=V{float(x),float(y),float(z)}*scale;
        float mu=a.d*scale;
        if(o.normal_guard&&n.norm2()<o.coherence*o.coherence){
            float endpoint;
            // For nonzero integer weights M/W <= 1. A .044 margin
            // exceeds the worst rounding bound (1 + sqrt(3))/64.
            if(!normal_primitive::certificate(mu,n,v,.044f,endpoint))return false;
            a.d=rnd((mu+o.normal_guard*(endpoint-mu))*(32.f*a.w));
            return true;
        }
        if(o.normal_select)a.d=rnd(normal_primitive::sided(mu,n,v,o.normal_select)*(32.f*a.w));
        return false;
    }
};
