// Used inside tracks_lsq. Keep the per-camera and shared-sensor blocks of
// the approximate normal matrix coupled in the preconditioner. Point
// elimination and the actual CG multiplication are left untouched.
struct Coupling {
    static constexpr int K=9;
    Vec col[K];
    void add(const Vec& u,const Vec& v,const Vec& x,const Vec& y,double weight){
        for(int j=0;j<K;++j){
            double a=x[j]*weight,b=y[j]*weight;
            for(int k=0;k<N;++k)col[j][k]+=u[k]*a+v[k]*b;
        }
    }
    // Replace C with B^-1 C, B is this camera's factored block. The
    // caller subtracts C^T B^-1 C from the common sensor block.
    void project(const System& b,System& shared){
        Coupling inv;
        for(int j=0;j<K;++j)inv.col[j]=b.solve(col[j]);
        for(int i=0;i<K;++i)for(int j=0;j<=i;++j)
            shared.v[i][j]-=col[i].dot(inv.col[j]);
        *this=inv;
    }
    void contract(Vec& common,const Vec& rhs)const{
        for(int k=0;k<K;++k)common[k]-=col[k].dot(rhs);
    }
    void lift(Vec& result,const Vec& solution)const{
        for(int k=0;k<K;++k)result.add(-solution[k],col[k]);
    }
};
inline void precondition(const vector<System>& pre,const vector<Coupling>& cross,const X& r,X& out){
    if(cross.empty()){
        for(size_t i=0;i<pre.size();++i)out[i]=pre[i].solve(r[i]);
        return;
    }
    Vec shared=r.back();
    for(size_t i=0;i<cross.size();++i){
        cross[i].contract(shared,r[i]);
        out[i]=pre[i].solve(r[i]);
    }
    out.back()=pre.back().solve(shared);
    for(size_t i=0;i<cross.size();++i)cross[i].lift(out[i],out.back());
}
