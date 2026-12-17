// Each surface realization gets its own maximum along the ray.
// Ground moves with the terrain at the observer. Distances are in metres.
#include <cmath>
#include <algorithm>
constexpr int N=8;
inline void interpolate(const float* field,int side,double x,double y,float* out){
    int i=(int)x, j=(int)y;
    float a=x-i,b=y-j;
    const float* f=field+(j*side+i)*N;
    for(int k=0;k<N;k++) out[k]=(1-b)*((1-a)*f[k]+a*f[k+N])+b*((1-a)*f[k+side*N]+a*f[k+side*N+N]);
}
extern "C" void trace(const float* field,int side,double step,double ox,double oy,
  const double* bearings,const double* d,const double* heights,double g,
  int nr,int nd,double* out){
    double R=1737400.,cx=side/2+ox/step,cy=side/2+oy/step;
    float origin[N]; interpolate(field,side,cx,cy,origin);
    double cs[4096],sn[4096];
    for(int j=0;j<nd;j++){cs[j]=cos(d[j]/R);sn[j]=sin(d[j]/R);}
    for(int i=0;i<nr;i++){
        double u=sin(bearings[i])/step,v=cos(bearings[i])/step;
        double best=-1.e30,nom=0;
        double maxh[2*N],range[2*N]={},fixed[2*N]={};
        std::fill(maxh,maxh+2*N,-1.e30);
        for(int j=0;j<nd;j++){
            double z=heights[i*nd+j];
            if(!std::isfinite(z)) continue;
            float shifts[N];interpolate(field,side,cx+d[j]*u,cy+d[j]*v,shifts);
            double vertical=(R+z)*cs[j]-(R+g+1.6),flat=(R+z)*sn[j];
            double base=vertical/flat;
            bool win=base>best;
            if(win){best=base;nom=d[j];}
            for(int k=0;k<2*N;k++){
                int index=k%N;
                double sign=k<N?1.:-1.,dz=sign*shifts[index];
                double h=(vertical+dz*cs[j]-sign*origin[index])/(flat+dz*sn[j]);
                if(win)fixed[k]=h;
                if(h>maxh[k]){maxh[k]=h;range[k]=d[j];}
            }
        }
        double *r=out+i*(2+6*N);
        r[0]=best;r[1]=nom;
        for(int k=0;k<2*N;k++){r[2+k]=maxh[k];r[2+2*N+k]=fixed[k];r[2+4*N+k]=range[k];}
    }
}
