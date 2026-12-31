// Evaluate a tangent chart where stereo coverage is intermittent.
// Project the proposed point into non-occluded cameras. Cross-view color
// dispersion, image contrast and angular span modulate propagation across
// the chart. A free-space veto applies even on a textureless white wall.
struct Light {
    float w,ww,change;
    V rgb,second,view;
    __device__ static V read(Maps m,int k){
        auto p=m.rgb+3ull*k;
        return V{float(p[0]),float(p[1]),float(p[2])};
    }
    __device__ void add(Maps m,int j,V q,V eye,float cos){
        int x=int(q.x/m.color_step),y=int(q.y/m.color_step);
        if(x<2||y<2||x+2>=m.cw||y+2>=m.ch)return;
        int id=(j*m.ch+y)*m.cw+x;
        V center=read(m,id);
        V left=read(m,id-2),right=read(m,id+2),up=read(m,id-2*m.cw),down=read(m,id+2*m.cw);
        V color=(center*4.f+left+right+up+down)*.125f;
        float high=(left-right).norm2()+(up-down).norm2()+(center-color).norm2()*4.f;
        float weight=cos*cos;
        w+=weight;ww+=weight*weight;
        view=view+eye*(weight*rsqrtf(eye.norm2()));
        rgb=rgb+color*weight;
        second=second+V{color.x*color.x,color.y*color.y,color.z*color.z}*weight;
        change+=weight*fminf(1600.f,high/6.f);
    }
};
struct Barrier {float allow,diffuse;uchar4 rgb;};
__device__ inline float trust(Light l,MomentOptions o,V& paint,float& angular){
    float inv=1.f/fmaxf(.00001f,l.w);
    paint=l.rgb*inv;
    V sqs=l.second*inv;
    float var=fmaxf(0.f,(sqs.x+sqs.y+sqs.z-paint.norm2())*(1.f/3.f));
    float exposure=.68f+.0025f*(paint.x+paint.y+paint.z)*(1.f/3.f);
    float bad=var/sq(o.paint_rgb*exposure)+l.change*inv/sq(o.paint_gradient*exposure);
    float strength=sat((l.w*l.w/(l.ww+.00001f)-1.f)*.46f);
    float spread=sat((sq(l.w)-l.view.norm2())/(sq(o.paint_angle)*fmaxf(.00001f,l.w*l.w-l.ww)));
    angular=strength*spread;
    return angular/(1.f+bad*bad);
}
// A max-product path with bounded travel distance. It cannot cross a node
// that was measured as free space. Break ties in fixed compass order.
__global__ void carry(const Node* source,Node* dest,const Barrier* edge,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Patch f=chart[blockIdx.y];
    if(i>=f.cols*f.rows)return;
    int x=i%f.cols,y=i/f.cols;i+=f.first;
    Node a=source[i];
    Barrier local=edge[i];
    if(local.allow>.06f && local.diffuse>.02f){
        V color=unpack(local.rgb);
        float maxscore=a.weight,dh=a.h;
        float spread=1.f/(o.paint_affinity*o.paint_affinity*3.f);
        for(int dir=0;dir<4;++dir){
            if((dir==0&&x==0)||(dir==1&&x+1==f.cols)||(dir==2&&y==0)||(dir==3&&y+1==f.rows))continue;
            int j=i+(dir==0?-1:dir==1?1:dir==2?-f.cols:f.cols);
            Node other=source[j];
            float diff=(color-unpack(edge[j].rgb)).norm2()*spread;
            float score=other.weight*(o.paint_decay/(1.f+diff))*local.allow;
            score*=.6f+.4f*local.diffuse;
            if(score>maxscore){maxscore=score;dh=other.h;}
        }
        if(maxscore>a.weight){
            float factor=sat((maxscore-a.weight)/(maxscore+.00001f));
            a.h+=factor*(.92f*dh-a.h);
            a.rgb=pack(unpack(a.rgb)*(1.f-factor)+color*factor);
            a.weight=maxscore;
        }
    }
    dest[i]=a;
}
