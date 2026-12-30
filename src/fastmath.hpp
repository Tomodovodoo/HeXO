// Inline exp and finiteness for the search's hot loops. MinGW's msvcrt exp runs an x87 long-double path
// (__expl_internal) and std::isfinite calls __fpclassify; together they took about a third of a Play producer's CPU.
// Sums over a policy use four single-precision lanes, which every x86-64 has.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace fastmath {

// True unless x is infinite or NaN.
inline bool finite(double x){uint64_t b;std::memcpy(&b,&x,sizeof b);return (b&0x7ff0000000000000ull)!=0x7ff0000000000000ull;}

// e^x within about 2 ulp: x = k ln2 + r with |r| <= ln2/2 (Cody-Waite split of ln2), e^r by its degree-13 Taylor
// polynomial (truncation below 1e-17 relative), scaled by 2^k through the exponent bits. NaN stays NaN, x < -746
// (and -inf) gives 0, x > 709.78 gives +inf; scales outside the normal exponent range go through std::ldexp.
inline double exp(double x){
 if(!(x>-746.))return x!=x?x:0.;
 if(x>709.782712893384)return std::numeric_limits<double>::infinity();
 const double k=(x*1.4426950408889634+6755399441055744.)-6755399441055744.;   // the nearest integer: 1.5*2^52 leaves no fraction bits
 const double r=(x-k*.6931471803691238)-k*1.9082149292705877e-10;
 double p=1./6227020800.;
 p=p*r+1./479001600.;p=p*r+1./39916800.;p=p*r+1./3628800.;p=p*r+1./362880.;p=p*r+1./40320.;p=p*r+1./5040.;
 p=p*r+1./720.;p=p*r+1./120.;p=p*r+1./24.;p=p*r+1./6.;p=p*r+.5;p=p*r+1.;p=p*r+1.;
 const int n=int(k);
 if(n<-1022 || n>1023)return std::ldexp(p,n);
 const uint64_t bits=uint64_t(n+1023)<<52;double scale;std::memcpy(&scale,&bits,sizeof scale);
 return p*scale;
}

using Floats=float __attribute__((vector_size(16)));
using Ints=int32_t __attribute__((vector_size(16)));
inline Floats load(const float* p){Floats v;std::memcpy(&v,p,sizeof v);return v;}
inline double sum(Floats v){return double(v[0])+v[1]+v[2]+v[3];}
// e^x for x of at most 88 within about 2e-7 relative, and 0 for x of -87 or less. The scalar version's steps with
// Cephes' expf polynomial.
inline Floats exp(Floats x){
 const Ints normal=x>-87.f;const Floats inside=(Floats)((Ints)x&normal);
 const Floats k=(inside*1.44269504f+12582912.f)-12582912.f;
 const Floats r=(inside-k*.693359375f)+k*2.12194440e-4f;
 Floats p=r*1.9875691500e-4f+1.3981999507e-3f;
 p=p*r+8.3333454000e-3f;p=p*r+4.1665795894e-2f;p=p*r+1.6666665459e-1f;p=p*r+5.0000001201e-1f;p=p*r*r+r+1.f;
 const Ints scale=(__builtin_convertvector(k,Ints)+127)<<23;
 return (Floats)((Ints)(p*(Floats)scale)&normal);
}
// The natural logarithm of normal positive x within about 1e-7 relative or absolute, by Cephes' logf.
inline Floats log(Floats x){
 const Ints bits=(Ints)x;Floats m=(Floats)((bits&0x007fffff)|0x3f000000);   // in [1/2, 1), then around 1
 const Ints small=m<.707106781186547524f;
 const Floats e=__builtin_convertvector((bits>>23)-126+small,Floats);
 m=m+(Floats)((Ints)m&small)-1.f;
 Floats p=m*7.0376836292e-2f-1.1514610310e-1f;
 p=p*m+1.1676998740e-1f;p=p*m-1.2420140846e-1f;p=p*m+1.4249322787e-1f;p=p*m-1.6668057665e-1f;
 p=p*m+2.0000714765e-1f;p=p*m-2.4999993993e-1f;p=p*m+3.3333331174e-1f;
 const Floats square=m*m;
 return m+(p*square*m-e*2.12194440e-4f-square*.5f)+e*.693359375f;
}
// The sum of e^(x[i]-top) over n values.
inline double exp_sum(const float* x,int n,float top){
 Floats total{};int i=0;for(;i+4<=n;i+=4)total+=exp(load(x+i)-top);
 double rest=0;if(i<n){float last[4]={};std::copy(x+i,x+n,last);const Floats e=exp(load(last)-top);for(int j=0;i+j<n;++j)rest+=e[j];}
 return sum(total)+rest;
}

}  // namespace fastmath
