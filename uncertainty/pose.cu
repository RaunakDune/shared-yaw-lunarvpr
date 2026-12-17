// One warp per image, map, heading and noise scale. Angles in degrees.
constexpr float D=57.29577951308232f;
__device__ float sum(float x) {
    for(int k=16;k;k>>=1) x+=__shfl_xor_sync(0xffffffff,x,k);
    return x;
}
__device__ float add(float a,float b){
    return fmaxf(a,b)+log1pf(expf(-fabsf(a-b)));
}
__device__ float residual(const float *h,float yaw,float x,float y,float p,float r,float &dp,float &dr){
    float sp,cp,sr,cr;
    sincosf(p/D,&sp,&cp);
    sincosf(r/D,&sr,&cr);
    float X=cr*x-sr*y,Y=sr*x+cr*y,Z=cp-sp*Y,V=cp*Y+sp;
    float hz=sqrtf(X*X+Z*Z);
    float a=10*(yaw+D*atan2f(X,Z))+3600;
    int j=(int)a;
    float e=h[j%3600]+(a-j)*(h[(j+1)%3600]-h[j%3600])-D*atan2f(V,hz);
    // Lag correspondences only for the proposal. Refresh for every quadrature node.
    dp=Z/fmaxf(hz,1e-6f);
    dr=cp*X/fmaxf(hz,1e-6f);
    return e;
}
extern "C" __global__ void pose(const float *maps,const float *obs,const float *init,
                                const float *gh,float *out,int M,int K,int n,int total){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=total)return;
    int lane=threadIdx.x%32;
    int k=id%K,m=(id/K)%M,scale=(id/(K*M))%3,q=id/(K*M*3);
    float yaw=k*(360.f/K),s=scale==2?.045f:(scale?.55f:.16f);
    const float *h=maps+3600*m;
    const float *v=obs+(q*32+lane)*3;
    float x=v[0],y=v[1],w=v[2];
    float p=init[2*q],r=init[2*q+1];
    float A,B,C;
    for(int pass=0;pass<8;pass++){
        float u,vv;
        float e=residual(h,yaw,x,y,p,r,u,vv);
        float z=pass==0?3.f:(pass==1?1.f:(pass==2?.45f:(pass==3?.16f:s)));
        float wt=3*w/(2*z*z+w*e*e);
        A=sum(wt*u*u)+1.f/81; B=sum(wt*u*vv); C=sum(wt*vv*vv)+1.f/36;
        float U=sum(wt*u*e)-(p+12)/81, V=sum(wt*vv*e)-r/36;
        float det=fmaxf(A*C-B*B,1.e-8f);
        if(pass<7){
            p=fminf(85.f,fmaxf(-85.f,p+(C*U-B*V)/det));
            r=fminf(110.f,fmaxf(-110.f,r+(A*V-B*U)/det));
        }
    }
    // Inverse Cholesky of the positive IRLS information.
    float l=sqrtf(A),b=B/l,c=sqrtf(fmaxf(C-b*b,1.e-8f));
    float Z=-1.e30f,W=-1.e30f,peak=-1.e30f,ml=-1.e30f;
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        float rr=r+gh[2*j]/c, pp=p+(gh[2*i]-b*(rr-r))/l;
        if(fabsf(pp)>=90 || fabsf(rr)>=180)continue;
        float u,vv;
        float e=residual(h,yaw,x,y,pp,rr,u,vv);
        // Student-t with 2 dof. Omit constants common to every hypothesis.
        float L=sum(w>0?(-logf(s)-1.5f*log1pf(w*e*e/(2*s*s))):0.f);
        float a=L-.5f*((pp+12)*(pp+12)/81+rr*rr/36);
        float wide=L-.5f*(pp*pp/900+rr*rr/1600);
        float corr=gh[2*i+1]+gh[2*j+1]-logf(l*c);
        Z=add(Z,a+corr);
        W=add(W,wide+corr);
        peak=fmaxf(peak,a);
        ml=fmaxf(ml,L);
    }
    if(lane==0){
        out[4*id]=Z; out[4*id+1]=W;
        out[4*id+2]=peak; out[4*id+3]=ml;
    }
}
