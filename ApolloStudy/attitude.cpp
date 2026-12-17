#include <cmath>
#include <algorithm>
// Fit a common first-order camera tilt to each hypothesized alignment.
extern "C" void attitude(const float* h,int n,int q,float* out) {
    float C[140],S[140],CC[113],SS[113],CS[113];
    for(int j=0;j<140;j++){
        float a=(j-69.5f)*float(M_PI/360.);
        C[j]=cosf(a);
        S[j]=sinf(a);
    }
    for(int d=-56;d<=56;d++){
        float xx=0,yy=0,xy=0;
        for(int j=std::max(2,2+d);j<std::min(138,138+d);j++){
            xx+=C[j]*C[j];yy+=S[j]*S[j];xy+=C[j]*S[j];
        }
        float det=xx*yy-xy*xy;
        CC[d+56]=yy/det; SS[d+56]=xx/det; CS[d+56]=-xy/det;
    }
    #pragma omp parallel for schedule(static)
    for(int p=0;p<n*q;p++){
        auto x=h+140*(n+p/n), y=h+140*(p%n);
        for(int d=-56;d<=56;d++){
            int lo=std::max(2,2+d), hi=std::min(138,138+d);
            float xc=0,xs=0;
            #pragma omp simd reduction(+:xc,xs)
            for(int j=lo;j<hi;j++){
                float e=x[j]-y[j-d];
                xc+=C[j]*e;xs+=S[j]*e;
            }
            float A=CC[56+d]*xc+CS[56+d]*xs;
            float B=CS[56+d]*xc+SS[56+d]*xs;
            float fit=0;
            #pragma omp simd reduction(+:fit)
            for(int j=lo;j<hi;j++){
                float e=x[j]-y[j-d]-A*C[j]-B*S[j], u=e*e;
                float a=x[j+2]-x[j-2]-A*(C[j+2]-C[j-2])-B*(S[j+2]-S[j-2]);
                float b=y[j-d+2]-y[j-d-2],g=(a-b)*(a-b);
                fit+=.45f/(1+u)+2.25f/(9+u)+.15f/(1+g)+.3f*a*b/(1+a*a+b*b);
            }
            out[p*113+d+56]=24*fit/(hi-lo)-.5f*(A*A+B*B)/144.f;
        }
    }
}
