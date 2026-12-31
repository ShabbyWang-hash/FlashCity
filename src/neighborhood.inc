namespace neighborhood {
__device__ void scan(int i,Grid g,Address a,const Sample* sites,const unsigned* votes,Plane& p,const MomentOptions& o){
    int cell=p.origin,b=cell/BS,k=g.keys[b];
    int ix=cell&7,iy=(cell>>3)&7,iz=(cell>>6)&7;
    Sample q=sites[i];
    vicinity::Test test{};
    #pragma unroll 1
    for(int z=-1;z<=1;++z)for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
        int j=neighbour(g,k,b,ix+x,iy+y,iz+z);
        if(j<0)continue;
        j=a.at(j);
        if(j<0)continue;
        Sample r=sites[j];
        V d=r.p-q.p+V{float(x),float(y),float(z)};
        test.insert(votes[j],r.eye,d,r.weight,p.n,o);
    }
    test.score(votes[i],q.weight,p,o);
}
#ifndef T0_DIAGNOSTIC_CPU
__global__ void correct(Grid g,Address a,int count,const Sample* sites,const unsigned* votes,Plane* planes,MomentOptions o){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){
        Plane p=planes[i];
        scan(i,g,a,sites,votes,p,o);
        planes[i]=p;
    }
}
#endif
}
