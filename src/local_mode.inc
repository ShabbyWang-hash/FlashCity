// Keep the area and confidence test unchanged. Estimate a more local
// distance in parallel using a rational kernel. At a crease, observations
// close along the tangent can still be several cells off in depth. The
// second metric penalizes tangential and orthogonal errors independently.
// A single-plane neighbourhood has the same signed distance for both fits.
struct Mode {
    int weight,sum;
    __device__ void add(float d2,float z,int w,const MomentOptions& o){
        float r=1.f+o.modal_space*d2+o.modal_depth*z*z;
        float influence=(1.f+o.modal_mass*w/512.f)/r;
        influence=1.f+o.modal_order*(influence-1.f);
        float scale=fminf(influence/r,1.f);
        int m=rnd(16.f*w*scale);
        weight+=m;
        sum+=rnd(4.f*m*z);
    }
    __device__ void apply(Field& f,const MomentOptions& o)const{
        if(weight<=4||f.w<o.strength*512.f)return;
        float inv=1.f/f.w;
        V n=V{float(f.nx),float(f.ny),float(f.nz)}*(inv*(1.f/16.f));
        float base=f.d*(inv*(1.f/32.f)),vote=sum*(.25f/weight);
        float t=sat((1.f-n.norm2())/o.modal_turn);
        float gain=o.modal_gain*(o.modal_flat+(1.f-o.modal_flat)*t);
        float step=fminf(o.modal_clip,fmaxf(-o.modal_clip,(vote-base)*gain));
        f.d+=rnd(32.f*f.w*step);
    }
};
