#pragma once
// Near a similarity gauge, subtracting the reprojected point contribution
// leaves a small normal-equation residual. Keep the factor and both sums
// in double precision on this path, including for weak triangulations.
struct XYZ {
    double x=0,y=0,z=0;
    void add(V a,double w){x+=w*a.x;y+=w*a.y;z+=w*a.z;}
    double dot(V a)const{return x*a.x+y*a.y+z*a.z;}
    V as_float()const{return {float(x),float(y),float(z)};}
};
struct PointInverse {
    double xx=0,yy=0,zz=0,xy=0,xz=0,yz=0;
    void add(V a,double w){
        double s=w*a.x,t=w*a.y,r=w*a.z;
        xx+=s*a.x;yy+=t*a.y;zz+=r*a.z;
        xy+=s*a.y;xz+=s*a.z;yz+=t*a.z;
    }
    PointInverse inverse(double pin)const{
        double d=std::max(1.e-8,(xx+yy+zz)*pin);
        double a=xx+d,b=yy+d,c=zz+d;
        PointInverse m{b*c-yz*yz,a*c-xz*xz,a*b-xy*xy,
                       yz*xz-xy*c,xy*yz-b*xz,xy*xz-a*yz};
        double r=1./std::max(1.e-24,a*m.xx+xy*m.xy+xz*m.xz);
        return {m.xx*r,m.yy*r,m.zz*r,m.xy*r,m.xz*r,m.yz*r};
    }
    XYZ apply(XYZ a)const{
        return {xx*a.x+xy*a.y+xz*a.z,xy*a.x+yy*a.y+yz*a.z,xz*a.x+yz*a.y+zz*a.z};
    }
    static PointInverse factor(Block& t,const vector<Row>& data,float pin){
        PointInverse sys;
        for(int i=t.first;i<t.last;++i){
            auto& row=data[i];sys.add(row.a,row.weight);sys.add(row.b,row.weight);
        }
        PointInverse q=sys.inverse(pin);
        t.a={float(q.xx),float(q.xy),float(q.xz)};
        t.b={float(q.xy),float(q.yy),float(q.yz)};
        t.c={float(q.xz),float(q.yz),float(q.zz)};
        return q;
    }
    XYZ distribute(const Block& t,const vector<Row>& rows,const X* p,X& y)const{
        XYZ rhs{};
        double u[24],v[24];
        for(int i=t.first;i<t.last;++i){
            const auto& r=rows[i];
            double a=r.rx,b=r.ry;
            if(p)r.evaluate(*p,a,b);
            u[i-t.first]=a;v[i-t.first]=b;
            rhs.add(r.a,r.weight*a);rhs.add(r.b,r.weight*b);
        }
        XYZ change=apply(rhs);
        for(int i=t.first;i<t.last;++i){
            const auto& r=rows[i];
            r.transpose(r.weight*(u[i-t.first]-change.dot(r.a)),r.weight*(v[i-t.first]-change.dot(r.b)),y);
        }
        return change;
    }
};
