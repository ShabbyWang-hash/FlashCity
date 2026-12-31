// Diagonal line search over a mesh. Jacobi updates and integer minima
// give identical answers for all scheduling orders. A final box test
// is only needed if the local constraints do not settle in 14 rounds.
__global__ void constrain(const Face* faces,int n,const Vertex* ref,const V* x,const int* before,int* after,
                          float area,int* changed,bool certify){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Face f=faces[i];
    V a=ref[f.a].p,b=ref[f.b].p,c=ref[f.c].p;
    int u=before[f.a],v=before[f.b],w=before[f.c];
    int shift=limit_motion(a,b,c,clip(a,x[f.a],u),clip(b,x[f.b],v),clip(c,x[f.c],w),area,certify);
    if(shift){
        atomicMax(after+f.a,min(16,shift+u));
        atomicMax(after+f.b,min(16,shift+v));
        atomicMax(after+f.c,min(16,shift+w));
        atomicExch(changed,1);
    }
}
__global__ void accept(int n,const Vertex* old,V* x,const int* limits){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)x[i]=clip(old[i].p,x[i],limits[i]);
}
void restrict_motion(Gpu<Vertex>& vertices,const Gpu<Face>& faces,V* new_position,float threshold){
    int n=vertices.n,nf=faces.n;
    Gpu<int> before(n),after(n),changed(1);
    before.zero();
    for(int j=0;j<=14;++j){
        changed.zero();
        GPU(cudaMemcpyAsync(after.p,before.p,before.size(),cudaMemcpyDeviceToDevice));
        constrain<<<ceildiv(nf,256),256>>>(faces.p,nf,vertices.p,new_position,before.p,after.p,
                                          threshold,changed.p,j==14);
        std::swap(before.p,after.p);
        if(!changed.at(0))break;
    }
    accept<<<ceildiv(n,256),256>>>(n,vertices.p,new_position,before.p);
}
