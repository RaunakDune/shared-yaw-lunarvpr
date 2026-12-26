// Forward filter over camera orientation on ridge-relative lattices.
// State: orientation at each usable view. A view may be an outlier (flat likelihood phi, orientation then follows motion only).
// A link i->j is a mixture of isotropic Gaussians around R_i U plus a restart from the normalized attitude prior.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
constexpr double D=180/M_PI;
struct Lat{int N,np,nr;double dy,dp,dr;};
static double norm1(double s,double d,double sg){ // sum over the infinite lattice of exp(-.5((s+n d)/sg)^2)
  double c=std::floor(-s/d);int w=int(5*sg/d)+2;double t=0;for(int n=-w;n<=w;n++){double x=s+(c+n)*d;t+=exp(-.5*x*x/(sg*sg));}return t;}
// B += weight * A convolved with N(0, diag(sy,sp,sr)^2) in heading, pitch, roll
static inline double total(double s,double d,double sg){return sg>=d?sg/d*std::sqrt(2*M_PI):norm1(s,d,sg);} // Poisson summation, relative error below 1e-8
template<int PP,int QQ>static void smoothT(const Lat&L,const float*pr,const double*A,const std::vector<char>&act,double sy,double sp,double sr,double wt,double*B){
  const int P=PP?PP:L.np,Q=QQ?QQ:L.nr;
  sy=std::max(sy,.35*L.dy);sp=std::max(sp,.35*L.dp);sr=std::max(sr,.35*L.dr);
  int W=std::min(int(4*sy/L.dy)+1,L.N/2-1);double ny=total(0,L.dy,sy);
  std::vector<double> gy(2*W+1);for(int d=-W;d<=W;d++)gy[d+W]=wt*exp(-.5*pow(d*L.dy/sy,2))/ny;
  double kp[64],kr[64],T[1024];const double cp=.5/(sp*sp),cr=.5/(sr*sr);
  for(int a=0;a<L.N;a++){if(!act[a])continue;const double*S=A+(size_t)a*P*Q;
    for(int d=-W;d<=W;d++){int b=((a+d)%L.N+L.N)%L.N;double s=pr[2*b]-pr[2*a],t=pr[2*b+1]-pr[2*a+1];
      if(fabs(s)>P*L.dp+4*sp||fabs(t)>Q*L.dr+4*sr)continue;
      double np=total(s,L.dp,sp),nr=total(t,L.dr,sr);if(np<1e-300||nr<1e-300)continue;
      const double ip=1/np,ir=1/nr;
      for(int k=0;k<2*P-1;k++){double x=s+(k-P+1)*L.dp;kp[k]=exp(-cp*x*x)*ip;}
      for(int k=0;k<2*Q-1;k++){double x=t+(k-Q+1)*L.dr;kr[k]=exp(-cr*x*x)*ir;}
      for(int i=0;i<P;i++){for(int q=0;q<Q;q++)T[i*Q+q]=0;for(int k=0;k<P;k++){const double c=kp[i-k+P-1];for(int q=0;q<Q;q++)T[i*Q+q]+=c*S[k*Q+q];}}
      double*O=B+(size_t)b*P*Q;const double g=gy[d+W];
      for(int k=0;k<Q;k++){const double*c=kr+Q-1-k;for(int i=0;i<P;i++){const double v=g*T[i*Q+k];for(int q=0;q<Q;q++)O[i*Q+q]+=v*c[q];}}
    }}}
static void smooth(const Lat&L,const float*pr,const double*A,const std::vector<char>&act,double sy,double sp,double sr,double wt,double*B){
  if(L.np==7&&L.nr==7)smoothT<7,7>(L,pr,A,act,sy,sp,sr,wt,B);else smoothT<0,0>(L,pr,A,act,sy,sp,sr,wt,B);}
static inline double tilt(const Lat&L,const float*pr,const double*B,int a,double p,double r){
  double u=(p-pr[2*a])/L.dp+(L.np-1)/2,v=(r-pr[2*a+1])/L.dr+(L.nr-1)/2;
  if(!(u>-1&&v>-1&&u<L.np&&v<L.nr))return 0;
  int i=int(floor(u)),j=int(floor(v));double f=u-i,g=v-j;const double*S=B+(size_t)a*L.np*L.nr;
  auto at=[&](int x,int y){return(x<0||y<0||x>=L.np||y>=L.nr)?0.:S[x*L.nr+y];};
  return (1-f)*((1-g)*at(i,j)+g*at(i,j+1))+f*((1-g)*at(i+1,j)+g*at(i+1,j+1));}
static inline double look(const Lat&L,const float*pr,const double*B,double y,double p,double r){
  double t=y/L.dy;t-=L.N*floor(t/L.N);int a=int(t);double f=t-a;a%=L.N;
  return(1-f)*tilt(L,pr,B,a,p,r)+f*tilt(L,pr,B,(a+1)%L.N,p,r);}
static void mark(const Lat&L,const double*A,double tot,std::vector<char>&act,double eps){
  int PQ=L.np*L.nr;for(int a=0;a<L.N;a++){double s=0;for(int k=0;k<PQ;k++)s+=A[(size_t)a*PQ+k];act[a]=s>eps*tot;}}
// Smoothed emission lattice: exp(b(f-32)) convolved with the slack mixture (weights .7/.3, scales 1 and 3).
extern "C" void emission(int S,int N,int np,int nr,double dp,double dr,double b,double sy,double sp,double sr,const float*pr,const float*f,float*E){
 #pragma omp parallel for schedule(dynamic,1)
 for(int s=0;s<S;s++){Lat L{N,np,nr,360./N,dp,dr};size_t M=(size_t)N*np*nr;std::vector<double>A(M),B(M,0.);double t=0;
   for(size_t k=0;k<M;k++){A[k]=exp(b*(f[s*M+k]-32));t+=A[k];}
   if(sy<=0){for(size_t k=0;k<M;k++)E[s*M+k]=A[k];continue;}
   std::vector<char>act(N);mark(L,A.data(),t,act,1e-9);
   smooth(L,pr+2*(size_t)s*N,A.data(),act,sy,sp,sr,.7,B.data());smooth(L,pr+2*(size_t)s*N,A.data(),act,3*sy,3*sp,3*sr,.3,B.data());
   for(size_t k=0;k<M;k++)E[s*M+k]=B[k];}}
// E: V x S x lattice. phi: V. Nodes K. For pair index ij (i<j, row-major over j then i): fail[K][pairs], cw/cs[K][pairs][C], U[K][pairs][9]
// out: K x S log evidence. head: K x S x 3 posterior-mean direction and mass of the last usable view (diagnostic).
extern "C" void filter(int V,int S,int N,int np,int nr,double dp,double dr,int K,int C,const float*pr,const float*E,const double*phi,
   const double*fail,const double*cw,const double*cs,const double*U,const double*tprior,double*out){
 int PN=V*(V-1)/2;Lat L{N,np,nr,360./N,dp,dr};size_t M=(size_t)N*np*nr;double dV=L.dy*dp*dr;
 #pragma omp parallel for collapse(2) schedule(dynamic,1)
 for(int k=0;k<K;k++)for(int s=0;s<S;s++){
   std::vector<std::vector<double>> al(V,std::vector<double>(M,0.));std::vector<double>mass(V,0.),B(M);std::vector<char>act(N);
   std::vector<std::vector<char>> on(V,std::vector<char>(N,0));
   double all=1;for(int v=0;v<V;v++)all*=phi[v];double Z=all;
   for(int j=0;j<V;j++){const float*e=E+((size_t)j*S+s)*M;const float*q=pr+2*((size_t)j*S+s)*N;
     double emax=0;for(size_t l=0;l<M;l++)emax=std::max(emax,(double)e[l]);double cut=std::max(1e-7*emax,1e-3*phi[j]); // dropped cells change Z by less than 0.1% per view
     // active targets
     std::vector<int>id;std::vector<double>P0,RR;id.reserve(8192);
     for(int a=0;a<N;a++){double y=a*L.dy/D,cy=cos(y),sy=sin(y);
       for(int i=0;i<np;i++){double p=q[2*a]+(i-(np-1)/2)*dp,cp=cos(p/D),sp=sin(p/D);
         for(int r=0;r<nr;r++){size_t l=((size_t)a*np+i)*nr+r;if(e[l]<=cut)continue;double ro=q[2*a+1]+(r-(nr-1)/2)*dr,cr=cos(ro/D),sr=sin(ro/D);
           id.push_back(l);P0.push_back(exp(-.5*pow((p-tprior[0])/tprior[1],2)-.5*pow((ro-tprior[2])/tprior[3],2))/(360*2*M_PI*tprior[1]*tprior[3]));
           // R = Ry Rx Rz
           double m[9]={cy*cr-sy*sp*sr,-cy*sr-sy*sp*cr,sy*cp, cp*sr,cp*cr,sp, -sy*cr-cy*sp*sr,sy*sr-cy*sp*cr,cy*cp};
           RR.insert(RR.end(),m,m+9);}}}
     double pre=1;for(int v=0;v<j;v++)pre*=phi[v];
     std::vector<double>pred(id.size());for(size_t x=0;x<id.size();x++)pred[x]=pre*P0[x];
     for(int i=0;i<j;i++){int ij=j*(j-1)/2+i;double skip=1;for(int v=i+1;v<j;v++)skip*=phi[v];
       double fl=fail[(size_t)k*PN+ij];
       for(size_t x=0;x<id.size();x++)pred[x]+=skip*fl*mass[i]*P0[x];
       if(fl>=1||mass[i]*skip<=0)continue;
       const double*u=U+((size_t)k*PN+ij)*9;const float*qi=pr+2*((size_t)i*S+s)*N;
       std::fill(B.begin(),B.end(),0.);bool any=false;
       for(int c=0;c<C;c++){double w=cw[((size_t)k*PN+ij)*C+c],sg=cs[((size_t)k*PN+ij)*C+c];if(w<=0)continue;any=true;
         smooth(L,qi,al[i].data(),on[i],sg,sg,sg,w*(1-fl),B.data());}
       if(!any)continue;
       for(size_t x=0;x<id.size();x++){const double*m=&RR[9*x];
         // source orientation = R_l U^T
         double f0=m[0]*u[6]+m[1]*u[7]+m[2]*u[8],f1=m[3]*u[6]+m[4]*u[7]+m[5]*u[8],f2=m[6]*u[6]+m[7]*u[7]+m[8]*u[8];
         double r0=m[3]*u[0]+m[4]*u[1]+m[5]*u[2],r1=m[3]*u[3]+m[4]*u[4]+m[5]*u[5];
         double p=D*asin(std::clamp(f1,-1.,1.));if(p<-45||p>35)continue;double y=D*atan2(f0,f2),ro=D*atan2(r0,r1);
         pred[x]+=skip*look(L,qi,B.data(),y,p,ro);}}
     double t=0;for(size_t x=0;x<id.size();x++){double v=pred[x]*e[id[x]];al[j][id[x]]=v;t+=v;}
     mass[j]=t*dV;mark(L,al[j].data(),t,on[j],1e-6);
     double post=1;for(int v=j+1;v<V;v++)post*=phi[v];Z+=mass[j]*post;}
   out[(size_t)k*S+s]=log(Z);}}
