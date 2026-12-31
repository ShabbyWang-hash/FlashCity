#pragma once
// Numerical unit for inward-facing captures. Each camera votes equally for the
// point nearest to the optical axes. Only poses enter, never pixel observations.
inline float focus_distance(const Scene& s){
    double m[3][4]{};
    for(const auto& c:s.cams){
        double r[3]={c.rz.x,c.rz.y,c.rz.z},p[3]={c.center.x,c.center.y,c.center.z};
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            double x=(i==j)-r[i]*r[j];
            m[i][j]+=x;m[i][3]+=x*p[j];
        }
    }
    for(int k=0;k<3;k++){
        double a=m[k][k];
        require(a>1.e-7*s.n(),"Cannot infer focus from near-parallel cameras");
        for(int j=k;j<4;j++)m[k][j]/=a;
        for(int i=0;i<3;i++)if(i!=k){
            double b=m[i][k];
            for(int j=k;j<4;j++)m[i][j]-=b*m[k][j];
        }
    }
    V x{float(m[0][3]),float(m[1][3]),float(m[2][3])};
    vector<float> z;
    for(const auto& c:s.cams)z.push_back((x-c.center).dot(c.rz));
    std::sort(z.begin(),z.end());
    float h=.5f*(z[z.size()/2]+z[(z.size()-1)/2]);
    require(h>0.f && std::isfinite(h),"Estimated focus must be positive");
    return h;
}
