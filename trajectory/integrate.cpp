// Rays in the first usable camera frame. Angles in degrees.
#include <cmath>
#include <algorithm>
constexpr double D=180/M_PI;
extern "C" void integrate(int n,int S,int N,int side,const double* ray,const double* map,double* out){
 #pragma omp parallel for schedule(dynamic,32)
 for(int k=0;k<S*N;k++){
   const double *h=map+3600*(k/N);
   double yaw=(k%N)*360./N,p=-12,r=0;
   for(int pass=0;pass<6+side*side;pass++){
     bool fit=pass<6;
     int t=pass-6;
     double dp=fit?0:((t/side+.5)/side-.5)*1.2;
     double dr=fit?0:((t%side+.5)/side-.5)*2.4;
     double P=p+dp,R=r+dr;
     double cp=cos(P/D),sp=sin(P/D),cr=cos(R/D),sr=sin(R/D);
     double a=0,b=0,c=0,u=0,v=0,sum=0,shape=0,err[4]={};
     for(int i=0;i<n;i++){
       const double *q=ray+5*i;
       if(q[3]==0)continue;
       double x=cr*q[0]-sr*q[1],y=sr*q[0]+cr*q[1],z=cp*q[2]-sp*y,V=cp*y+sp*q[2];
       double az=3600+10*(yaw+D*atan2(x,z));
       int j=int(az); double f=az-j;j%=3600;
       double e=h[j]*(1-f)+h[(j+1)%3600]*f-D*asin(std::clamp(V,-1.,1.));
       if(fit){
         double hor=std::max(1.e-8,hypot(x,z)),A=z/hor,B=cp*x/hor;
         double s=pass==0?1e5:pass==1?3:pass==2?1.2:.5;
         double w=q[3]/(1+e*e/(s*s));
         a+=w*A*A;b+=w*A*B;c+=w*B*B;u+=w*e*A;v+=w*e*B;
       }else{
         sum+=q[3]*(.65/(1+e*e/.0625)+.35/(1+e*e/.64));
         double d=e-err[i%4];shape+=q[4]/(1+d*d/.04);err[i%4]=e;
       }
     }
     if(fit){
       a+=.0002;c+=.0004;u-=.0002*(p+12);v-=.0004*r;
       double det=a*c-b*b;
       p=std::clamp(p+(c*u-b*v)/det,-36.,24.);
       r=std::clamp(r+(a*v-b*u)/det,-30.,30.);
     }else{
       out[k*side*side+t]=32*(.75*sum+.25*shape)-.5*pow((P+12)/9,2)-.5*pow(R/6,2);
     }
   }
 }
}
