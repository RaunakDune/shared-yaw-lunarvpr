// One angular bin = 0.5 degrees, height in tangent units times focal length.
#include <cmath>
#include <algorithm>
extern "C" void ridge(const float* h, int n, int q, float* out) {
  #pragma omp parallel for schedule(static)
  for(int p=0;p<n*q;p++){
    auto x=h+140*(n+p/n), y=h+140*(p%n);
    for(int d=-56;d<=56;d++){
      int lo=std::max(2,2+d), hi=std::min(138,138+d);
      float base=0, fine=0, med=0, grad=0, off=0, gpow=0, curve=0;
      #pragma omp simd reduction(+:base,fine,med,grad,off,gpow,curve)
      for(int j=lo;j<hi;j++){
        float e=x[j]-y[j-d], u=e*e;
        float a=x[j+2]-x[j-2], b=y[j-d+2]-y[j-d-2], g=(a-b)*(a-b);
        float c=x[j+2]+x[j-2]-y[j-d+2]-y[j-d-2]-2*e;
        base+=u; fine+=1/(1+u); med+=9/(9+u); grad+=1/(1+g);
        off+=e; gpow+=2*a*b/(1+a*a+b*b); curve+=1/(1+c*c);
      }
      float* r=out+(p*113+d+56)*7;
      float z=1.f/(hi-lo);
      r[0]=-std::sqrt(base*z);r[1]=fine*z;r[2]=med*z;r[3]=grad*z;
      r[4]=-std::sqrt(std::max(0.f,base*z-off*z*off*z));r[5]=gpow*z;r[6]=curve*z;
    }
  }
}

