#pragma once
// A small Galerkin solve inside the sparse camera normal equations.
// Z contains vectors in CAMERA parameter space. Points never return
// to the main PCG state. All inner products are evaluated in double.
struct CoarseSolve {
    static constexpr int limit=40;
    using Coeff=std::array<double,limit>;
    vector<X> z,az;
    Coeff chol[limit]{};
    double dot(const X& a,const X& b)const{
        double total=0;
        for(size_t i=0;i<a.size();++i)total+=a[i].dot(b[i]);
        return total;
    }
    template<class Op> void build(vector<X> modes,Op apply){
        z.clear();az.clear();
        for(auto& candidate:modes){
            int i=int(z.size());
            require(i<limit,"Too many coarse modes");
            X product(candidate.size());apply(candidate,product);
            double energy=dot(candidate,product);
            if(!(energy>1.e-12&&std::isfinite(energy)))continue;
            double pivot=energy;
            for(int j=0;j<i;++j){
                double x=.5*(dot(candidate,az[j])+dot(z[j],product));
                for(int k=0;k<j;++k)x-=chol[i][k]*chol[j][k];
                double u=x/chol[j][j];
                chol[i][j]=u;
                pivot-=u*u;
            }
            // Reject numerically dependent modes rather than amplifying
            // small errors in the matrix-free point projection.
            if(!(pivot>energy*1.e-6))continue;
            chol[i][i]=std::sqrt(pivot);
            z.push_back(std::move(candidate));
            az.push_back(std::move(product));
        }
    }
    Coeff project(const vector<X>& basis,const X& x)const{
        Coeff b{};
        for(size_t j=0;j<basis.size();++j)b[j]=dot(basis[j],x);
        return b;
    }
    Coeff solve(Coeff b)const{
        for(size_t i=0;i<z.size();++i){
            for(size_t j=0;j<i;++j)b[i]-=chol[i][j]*b[j];
            b[i]/=chol[i][i];
        }
        for(int i=int(z.size())-1;i>=0;--i){
            for(size_t j=i+1;j<z.size();++j)b[i]-=chol[j][i]*b[j];
            b[i]/=chol[i][i];
        }
        return b;
    }
    void update(X& x,const vector<X>& basis,const Coeff& weights,double sign)const{
        for(size_t j=0;j<basis.size();++j)
            for(size_t i=0;i<x.size();++i)x[i].add(sign*weights[j],basis[j][i]);
    }
    void initial(X& state,X& residual)const{
        if(z.empty())return;
        Coeff w=solve(project(z,residual));
        update(state,z,w,1.);update(residual,az,w,-1.);
    }
    // For P = Z (Z' A Z)^-1 Z', use
    // P + (I - P A) B^-1 (I - A P). The operator is self-adjoint
    // even if roundoff leaves residuals outside the complement of Z.
    void apply(const vector<System>& pre,const vector<Coupling>& cross,const X& r,X& out,X& buffer)const{
        if(z.empty()){precondition(pre,cross,r,out);return;}
        buffer=r;
        Coeff w=solve(project(z,r));
        update(buffer,az,w,-1.);
        precondition(pre,cross,buffer,out);
        Coeff v=solve(project(az,out));
        for(size_t j=0;j<z.size();++j)w[j]-=v[j];
        update(out,z,w,1.);
    }
};
