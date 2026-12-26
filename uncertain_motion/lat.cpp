// Ridge-relative orientation lattice. For each heading fit pitch/roll robustly, then score a tilt box around it.
#include <cmath>
#include <algorithm>
#include <vector>
constexpr double D=180/M_PI;
struct Ray{double x,y,z,w,s;};
static inline double elev(const double*h,const double*q,double yaw,double cp,double sp,double cr,double sr,double&A,double&B){
  double x=cr*q[0]-sr*q[1],y=sr*q[0]+cr*q[1],z=cp*q[2]-sp*y,V=cp*y+sp*q[2];
  double az=3600+10*(yaw+D*atan2(x,z));int j=int(az);double f=az-j;j%=3600;
  double hor=std::max(1e-8,sqrt(x*x+z*z));A=z/hor;B=cp*x/hor;
  return h[j]*(1-f)+h[(j+1)%3600]*f-D*asin(std::clamp(V,-1.,1.));}
static void fit(int n,const double*ray,const double*h,double yaw,double&p,double&r){
  for(int pass=0;pass<8;pass++){
    double cp=cos(p/D),sp=sin(p/D),cr=cos(r/D),sr=sin(r/D),a=0,b=0,c=0,u=0,v=0;
    double s=pass==0?1e5:pass==1?3:pass==2?1.2:.5;
    for(int i=0;i<n;i++){const double*q=ray+5*i;if(q[3]==0)continue;double A,B,e=elev(h,q,yaw,cp,sp,cr,sr,A,B);
      double w=q[3]/(1+e*e/(s*s));a+=w*A*A;b+=w*A*B;c+=w*B*B;u+=w*e*A;v+=w*e*B;}
    a+=.0002;c+=.0004;u-=.0002*(p+12);v-=.0004*r;double det=a*c-b*b;
    p=std::clamp(p+(c*u-b*v)/det,-40.,28.);r=std::clamp(r+(a*v-b*u)/det,-34.,34.);}}
static double score(int n,const double*ray,const double*h,double yaw,double P,double R){
  double cp=cos(P/D),sp=sin(P/D),cr=cos(R/D),sr=sin(R/D),sum=0,shape=0,err[4]={},A,B;
  for(int i=0;i<n;i++){const double*q=ray+5*i;if(q[3]==0)continue;double e=elev(h,q,yaw,cp,sp,cr,sr,A,B);
    sum+=q[3]*(.65/(1+e*e/.0625)+.35/(1+e*e/.64));double d=e-err[i%4];shape+=q[4]/(1+d*d/.04);err[i%4]=e;}
  return 32*(.75*sum+.25*shape);}
// ray n x 5, map S x 3600. pr: S x N x 2, out: S x N x np x nr
extern "C" void lattice(int n,int S,int N,int np,int nr,double dp,double dr,const double*ray,const double*map,float*pr,float*out){
 #pragma omp parallel for schedule(dynamic,16)
 for(int k=0;k<S*N;k++){const double*h=map+3600*(k/N);double yaw=(k%N)*360./N,p=-12,r=0;
   fit(n,ray,h,yaw,p,r);pr[2*k]=p;pr[2*k+1]=r;
   for(int i=0;i<np;i++)for(int j=0;j<nr;j++)out[(size_t)k*np*nr+i*nr+j]=score(n,ray,h,yaw,p+(i-(np-1)/2)*dp,r+(j-(nr-1)/2)*dr);}}
