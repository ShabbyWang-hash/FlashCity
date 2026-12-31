namespace contour_gpu {
__global__ void prepare(Grid g,unsigned* graph,unsigned char* support,MomentOptions o){
    int b=blockIdx.x,i=threadIdx.x,at=b*BS+i;
    support[at]=0;
    Cell base=g.cells[at];
    if(base.tsdf==missing)return;
    int changed=0;
    rootcheck::Sample c[8];
    c[0]={base.tsdf,base.rgb.w};
    #pragma unroll
    for(int j=1;j<8;++j){
        int m=g.offset(b,i,j&1,(j>>1)&1,j>>2);
        if(m<0)return;
        Cell a=g.cells[m];
        if(a.tsdf==missing)return;
        c[j]={a.tsdf,a.rgb.w};
        changed|=(a.tsdf>0)!=(base.tsdf>0);
    }
    if(!changed)return;
    unsigned word=contour::graph(c,o);
    graph[at]=word;
    support[at]=contour::initial(word,o.contour_start);
}
__global__ void contract(Grid g,const unsigned* graph,unsigned char* active,int odd,float penalty){
    int b=blockIdx.x,j=threadIdx.x;
    int z=j>>5,y=(j>>2)&7,x=2*(j&3)+((odd+y+z)&1);
    int i=x+8*y+64*z;
    int at=b*BS+i;
    unsigned w=graph[at];
    if(!w)return;
    unsigned mask=0;
    #pragma unroll
    for(int k=0;k<6;++k){
        if(!contour::length(w,k))continue;
        int s=2*(k&1)-1;
        int other=g.offset(b,i,(k<2)*s,((k>>1)==1)*s,(k>=4)*s);
        if(other>=0&&active[other])mask|=1u<<k;
    }
    active[at]=contour::choose(w,mask,active[at]!=0,penalty);
}
// Reuse the edge offsets and cell codes reserved for triangle extraction.
// The next kernel reads only its own byte before replacing it by the MC code.
void regularize(Grid g,Gpu<unsigned>& graph,Gpu<unsigned char>& support,int n,MomentOptions o){
    prepare<<<n,BS>>>(g,graph.p,support.p,o);
    for(int i=0;i<o.contour;++i){
        contract<<<n,BS/2>>>(g,graph.p,support.p,0,o.contour_penalty);
        contract<<<n,BS/2>>>(g,graph.p,support.p,1,o.contour_penalty);
    }
    graph.zero();
}
}
