"""Score the same station and pose grids for three matched terrain treatments."""
import numpy as np,sys,time,hashlib
from pathlib import Path
sys.path.append('../terrain_covariance')
from infer_helpers import integrate
from gpu import compile_kernel
from apollo import inputs

def build():
    s=Path('../uncertainty/pose.cu').read_text(encoding='utf-8-sig')
    hmm=Path('../correlated/visibility.cuh').read_text(encoding='utf-8-sig').split('__device__ void variants')[0]
    i=s.index('extern "C"')
    s=s[:i]+hmm+s[i:]
    s=s.replace('float &dp,float &dr){','float &dp,float &dr,float &pos){')
    s=s.replace('int j=(int)a;', 'int j=(int)a; pos=a;')
    s=s.replace('maps+3600*m','maps+118800*m').replace('float u,vv;','float u,vv,pos;').replace(',u,vv);',',u,vv,pos);')
    s=s.replace('float Z=-1.e30f,W=-1.e30f,peak=-1.e30f,ml=-1.e30f;', 'float Z[4]={-1.e30f,-1.e30f,-1.e30f,-1.e30f};')
    s=s[:s.index('        // Student-t')]+"""
        float prior=-.5f*((pp+12)*(pp+12)/81+rr*rr/36);
        float corr=gh[2*i+1]+gh[2*j+1]-logf(l*c);
        float hidden=w>0?density((e+2.f)*sqrtf(w),4.f):1.f;
        float ll[4]={-1.e30f,-1.e30f,-1.e30f,-1.e30f};
        int x0=(int)pos,ix=x0%3600,iy=(x0+1)%3600;
        float frac=pos-x0,nom=h[ix]+frac*(h[iy]-h[ix]);
        #pragma unroll 1
        for(int g=0;g<33;g++){
            const float *p=h+3600*g;
            float d=p[ix]+frac*(p[iy]-p[ix])-nom;
            float visible=w>0?density((e+d)*sqrtf(w),s):1.f;
            float L=forward32(visible,visible,hidden,lane);
            // Equal numbers of positive and negative field realizations in each half.
            int j=g==0?0:(g>16?1:2+((g-1)%8)/4);
            ll[j]=add(ll[j],L);
        }
        for(int t=0;t<4;t++)
            Z[t]=add(Z[t],ll[t]+prior+corr-logf(t==0?1.f:(t==1?16.f:8.f)));
    }
    if(lane==0)for(int t=0;t<4;t++)out[4*id+t]=Z[t];
}
"""
    Path('pose.cu').write_text(s)

if __name__=='__main__':
    if 'photo' in sys.argv:
        from report import verify
        verify()
    if 'build' in sys.argv:build()
    kernel=compile_kernel()
    for tag in sys.argv[1:]:
        if not tag.isnumeric():continue
        name=('photo' if 'photo' in sys.argv else 'block')+tag
        path=Path(name+'.npz')
        data=np.load(path)
        bank=data['bank']
        if 'photo' in sys.argv:
            m=int(tag)
            T,E,F=inputs(m)
            assert np.max(abs(T-bank[:,0,0]))<.001
            extra={}
        else:
            E=data['edges'].reshape(-1,96,2)
            F=np.full(len(E),256/np.tan(np.deg2rad(24.5)))
            extra=dict(edges=E,meta=data['meta'])
        assert bank.shape[1:]==(5,33,3600)
        t=time.time()
        flat=bank.reshape(-1,33,3600)
        low=integrate(kernel,flat,E,F,3,720)
        scores=integrate(kernel,flat,E,F,5,1440)
        np.savez_compressed('scores_'+name+'.npz',values=scores,coarse=low,stats=data['stats'],
          ranges=data['ranges'][:,0],sha=hashlib.sha256(path.read_bytes()).hexdigest(),**extra)
        print(name,time.time()-t,flush=True)
