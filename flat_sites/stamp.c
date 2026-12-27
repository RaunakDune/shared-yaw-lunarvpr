// Add craters to a height field. gcc -O3 -march=native -shared -fPIC -o stamp.so stamp.c -lm
#include <math.h>
static double lim(double a,double b,double x){return x<a?a:x>b?b:x;}
void stamp(float*z,int n,double st,int m,const double*I,const double*J,const double*D,const double*F,const double*E){
 for(int q=0;q<m;q++){double w=D[q]/2/st;int c=(int)(2.2*w+2);int a=(int)lim(0,n,I[q]-c),b=(int)lim(0,n,I[q]+c+1),s=(int)lim(0,n,J[q]-c),t=(int)lim(0,n,J[q]+c+1);
  for(int i=a;i<b;i++)for(int j=s;j<t;j++){double y=(i-I[q])/w,x=(j-J[q])/w*E[q],d=sqrt(x*x+y*y);if(d>2.2)continue;double u=(d-1.05)/.22;z[(long)i*n+j]+=(float)(D[q]*F[q]*(.22*exp(-u*u)-(d<1?1-d*d:0)));}}}
