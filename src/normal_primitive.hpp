#pragma once
#include "core.hpp"
// Integrate the radial kernel between the tangent plane and a query.
// In radius units let q be the squared distance, b the squared normal
// offset z^2, a=1-q+b. Then
//    integral_0^z (a-t^2)^2 dt / z
//      = (1-q)^2 + 4(1-q)b/3 + 8b^2/15.
// Three nonnegative terms avoid cancellation near tangent boundaries.
// Compact support is restored through a smooth taper in the outer shell.
namespace normal_primitive {
// E[n] is used only as a direction. With d_i = (x-p_i).n_i and
// h = E[n]/|E[n]| we marginalize w_i (1 + beta h.n_i) exactly
// through a vector first moment. w_i and coverage are unchanged.
HD float sided(float mu,V mean,V product,float beta){
    float t=mean.norm();
    if(t<=1.e-6f)return mu;
    return (mu+(beta/t)*mean.dot(product))/(1.f+beta*t);
}
// Every direction h, |h| <= 1, produces a nonnegative reweighting of
// the original measures by 1+h.n_i. Test the complete range of signed
// predictions (mu+h.product)/(1+h.mean) where mean has norm < 1.
// The endpoint nearest zero is the stable, smaller-magnitude root.
HD bool certificate(float mu,V mean,V product,float margin,float& endpoint){
    float a=1.f-mean.norm2();
    float b=mu-mean.dot(product);
    float c=mu*mu-product.norm2();
    if(!(a>0.f&&fabsf(mu)>product.norm()+margin&&c>0.f))return false;
    V v=product-mean*mu;
    float t=mean.dot(v);
    // b*b-a*c = (1-|mean|^2)|v|^2 + (mean.v)^2.
    // This avoids subtracting nearly identical squares near a double root.
    float den=fabsf(b)+sqrtf(a*v.norm2()+t*t);
    if(!(den>0.f))return false;
    endpoint=copysignf(c/den,mu);
    return true;
}
HD float weight(float q,float b,float mix,float core){
    float u=fmaxf(0.f,1.f-q);
    float y=fminf(1.f,fmaxf(0.f,(q-core)/(1.f-core)));
    float t=1.f-y*y;
    return u*u+mix*t*t*b*((4.f/3.f)*u+(8.f/15.f)*b);
}
// With fixed tangential offset the support is a chord of half-length
// sqrt(a). Normalize signed distance by that half-length. The two-site
// response in the overlap is cubic, including a concave quadratic limit.
HD float chord(float q,float b,float decay,float flat,float shape=0.f){
    float a=fminf(1.f,fmaxf(0.f,1.f-q+b));
    float u=fminf(1.f,sqrtf(b/fmaxf(a,1.e-16f)));
    // At shape = 1 and decay = 0 the signed response is
    // f(u) = u - 2u^3 + u^4 with f"(u) = -12 u(1-u).
    return a*(1.f-flat+flat*a)*(1.f-u)*(1.f-decay*u)*(1.f+shape*u*(1.f-u));
}
HD float radial(float q,float b,const MomentOptions& o){
    if(o.primitive>0.f)return weight(q,b,o.primitive,o.primitive_core);
    float base=(1.f-q)*(1.f-q);
    if(o.normal_chord>0.f){
        float v=chord(q,b,o.chord_decay,o.chord_flat,o.chord_shape);
        return base+o.normal_chord*(v-base);
    }
    return base;
}
}
