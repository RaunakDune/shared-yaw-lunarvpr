// Matrix rows are previous states and columns are current states (visible, hidden).
// A parallel prefix reduction sums every visibility sequence on the 32-ray chain.
__device__ float density(float e,float s) {
    float t=1.f+.5f*(e/s)*(e/s);
    return rsqrtf(t)/(s*t);
}
__device__ float forward32(float visible,float start,float hidden,int lane){
    float a=.95f*visible,b=.05f*hidden,c=.25f*start,d=.75f*hidden;
    float logscale=0.f;
    #pragma unroll
    for(int j=1;j<32;j*=2) {
        float A=__shfl_down_sync(0xffffffff,a,j);
        float B=__shfl_down_sync(0xffffffff,b,j);
        float C=__shfl_down_sync(0xffffffff,c,j);
        float D=__shfl_down_sync(0xffffffff,d,j);
        float ls=__shfl_down_sync(0xffffffff,logscale,j);
        float aa=a*A+b*C,bb=a*B+b*D,cc=c*A+d*C,dd=c*B+d*D;
        float t=aa+bb+cc+dd;
        a=aa/t; b=bb/t; c=cc/t; d=dd/t;
        logscale+=ls+logf(t);
    }
    float result=logscale+logf((5.f*(a+b)+c+d)/6);
    return __shfl_sync(0xffffffff,result,0);
}
__device__ void variants(float e,float w,float s,int lane,float *ll){
    float q=e*sqrtf(w);
    float last=__shfl_up_sync(0xffffffff,q,1);
    float ww=__shfl_up_sync(0xffffffff,w,1);
    float base=w>0?density(q,s):1.f;
    // AR innovations apply only within an unbroken visible run.
    const float rho=.75f;
    float linked=(lane>0 && ww>0 && w>0)?density(q-rho*last,s*sqrtf(1-rho*rho)):base;
    float hidden=w>0?density((e+2.f)*sqrtf(w),4.f):1.f;
    ll[0]=sum(logf(base));
    ll[1]=sum(logf(linked));
    ll[2]=forward32(base,base,hidden,lane);
    ll[3]=forward32(linked,base,hidden,lane);
}
