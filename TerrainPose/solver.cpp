// Fixed yaw grid. Iteratively rotate calibrated rays and find their visible DEM correspondences.
// Axes x right, y up, z forward. The vertical residual is in degrees.
#include <cmath>
#include <algorithm>
constexpr int N=96;
constexpr double deg=180./M_PI;
extern "C" void solve(const float *map, const float* edges, int Q, int S, double f, float* out){
 #pragma omp parallel for schedule(dynamic,4)
 for(int iq=0;iq<Q*S;iq++){
    int q=iq/S, st=iq%S;
    const float* h=map+3600*st;
    double x[N],y[N],w[N],norm[N],sw=0;
    for(int j=0;j<N;j++){
        x[j]=(18.+5*j-255.5)/f;
        y[j]=(255.5-edges[2*(q*N+j)])/f;
        w[j]=edges[2*(q*N+j)+1]; sw+=w[j];
        norm[j]=1/std::sqrt(1+x[j]*x[j]+y[j]*y[j]);
    }
    for(int k=0;k<720;k++){
        double pitch=-12,roll=0, score=0, coarse=0;
        for(int pass=0;pass<6;pass++){
            double cr=cos(roll/deg),sr=sin(roll/deg),cp=cos(pitch/deg),sp=sin(pitch/deg);
            double a=0,b=0,c=0,u=0,v=0,sim=0,shape=0,sg=0;
            double res[N];
            for(int j=0;j<N;j++){
                double X=cr*x[j]-sr*y[j],Y=sr*x[j]+cr*y[j];
                double Z=cp-sp*Y, V=cp*Y+sp;
                double hor=sqrt(X*X+Z*Z);
                double bearing=5*k+10*deg*atan2(X,Z)+3600;
                int ix=(int)bearing;
                double frac=bearing-ix;
                ix%=3600;
                double pred=h[ix]*(1-frac)+h[(ix+1)%3600]*frac;
                double e=pred-deg*asin(V*norm[j]);
                res[j]=e;
                double dp=Z/hor,dr=cp*X/hor;
                double scale=pass==0?1e6:(pass==1?2.0:(pass==2?.8:.4));
                double wt=w[j]/(1+e*e/(scale*scale));
                a+=wt*dp*dp; b+=wt*dp*dr; c+=wt*dr*dr;
                u+=wt*dp*e; v+=wt*dr*e;
                if(pass==5 || pass==0){
                    sim+=w[j]*(.65/(1+e*e/.0625)+.35/(1+e*e/.64));
                    if(j>=4){
                        double l=w[j]*w[j-4],t=e-res[j-4];
                        shape+=l/(1+t*t/.04); sg+=l;
                    }
                }
            }
            if(pass==5 || pass==0){
                score=32*(.75*sim/(sw+1.e-6)+.25*shape/(sg+1.e-6));
                if(pass==0)coarse=score;
            }
            if(pass<5){
                double reg=(pass==0?.02:.002);
                a+=reg; c+=reg*2;u-=reg*(pitch+12);v-=2*reg*roll;
                double det=a*c-b*b;
                pitch=std::clamp(pitch+(c*u-b*v)/det,-32.,18.);
                roll=std::clamp(roll+(a*v-b*u)/det,-24.,24.);
            }
        }
        float *o=out+5*(iq*720+k);
        o[0]=score-.5*pow((pitch+12)/9,2)-.5*pow(roll/6,2);
        o[1]=pitch; o[2]=roll; o[3]=score; o[4]=coarse;
    }
 }
}

