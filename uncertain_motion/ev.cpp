// View score at arbitrary orientations. Same kernels as trajectory/integrate.cpp, no tilt prior.
#include <cmath>
#include <algorithm>
constexpr double D=180/M_PI;
static inline double view(int n,const double*ray,const double*h,const double*R){
  double sum=0,shape=0,err[4]={};
  for(int i=0;i<n;i++){const double*q=ray+5*i;
    double x=R[0]*q[0]+R[1]*q[1]+R[2]*q[2],V=R[3]*q[0]+R[4]*q[1]+R[5]*q[2],z=R[6]*q[0]+R[7]*q[1]+R[8]*q[2];
    double az=3600+10*D*atan2(x,z);int j=int(az);double f=az-j;j%=3600;
    double e=h[j]*(1-f)+h[(j+1)%3600]*f-D*asin(std::clamp(V,-1.,1.));
    if(q[3]>0){sum+=q[3]*(.65/(1+e*e/.0625)+.35/(1+e*e/.64));
      double d=e-err[i%4];shape+=q[4]/(1+d*d/.04);err[i%4]=e;}}
  return 32*(.75*sum+.25*shape);}
extern "C" void eval(int n,int K,const double*ray,const double*h,const double*R,double*out){
 #pragma omp parallel for schedule(static)
 for(int k=0;k<K;k++)out[k]=view(n,ray,h,R+9*k);}
