"""Integrate over full terrain field draws, attitude, position, scale and visibility."""
from pathlib import Path
import sys,time
import numpy as np
sys.path.insert(0,'../uncertainty')
from gpu import prepare,compile_kernel,tensor,torch
from apollo import inputs

names=['Imbrium','Tranquillitatis','far_n','far_s','north','south']

def fields(bank,dist,seed):
    # Observer-centred 3D points. Map units are metres and degrees.
    rng=np.random.default_rng(seed)
    az=np.deg2rad(np.arange(3600)*.1)
    ans=[]
    for h,r in zip(bank.reshape(-1,3600),dist.reshape(-1,3600).astype(float)):
        xyz=np.stack([r*np.sin(az),r*np.cos(az),r*np.tan(np.deg2rad(h))],1)
        # 256 frequency pairs approximate a Gaussian kernel of length 250 m.
        freq=rng.normal(size=(3,256))/250
        phase=(xyz@freq).astype('f')
        basis=np.concatenate([np.cos(phase),np.sin(phase)],axis=1)
        g=(basis@rng.normal(size=(512,8)).astype('f'))/16
        # Linear response in elevation for 2 m vertical SD, capped at 0.25 deg.
        sd=np.minimum(.25,np.rad2deg(2*np.cos(np.deg2rad(h))**2/r))
        ans.append(np.vstack([h,g.T*sd]))
    return np.stack(ans)

def build():
    s=Path('../uncertainty/pose.cu').read_text(encoding='utf-8-sig')
    hmm=Path('../correlated/visibility.cuh').read_text(encoding='utf-8-sig').split('__device__ void variants')[0]
    i=s.index('extern "C"')
    s=s[:i]+hmm+s[i:]
    s=s.replace('float &dp,float &dr){','float &dp,float &dr,int &idx){')
    s=s.replace('int j=(int)a;', 'int j=(int)a; idx=((int)(a+.5f))%3600;')
    s=s.replace('maps+3600*m','maps+32400*m').replace('float u,vv;','float u,vv; int idx;').replace(',u,vv);',',u,vv,idx);')
    s=s.replace('float Z=-1.e30f,W=-1.e30f,peak=-1.e30f,ml=-1.e30f;', 'float Z[4]={-1.e30f,-1.e30f,-1.e30f,-1.e30f};')
    s=s[:s.index('        // Student-t')]+"""
        float prior=-.5f*((pp+12)*(pp+12)/81+rr*rr/36);
        float corr=gh[2*i+1]+gh[2*j+1]-logf(l*c);
        float base=w>0?density(e*sqrtf(w),s):1.f;
        float hidden=w>0?density((e+2.f)*sqrtf(w),4.f):1.f;
        float ll[4]={forward32(base,base,hidden,lane),0.f,-1.e30f,-1.e30f};
        float marginal=0.f;
        #pragma unroll 1
        for(int g=0;g<8;g++){
            float delta=h[3600*(g+1)+idx];
            for(int sign=-1;sign<=1;sign+=2){
                float visible=w>0?density((e+sign*delta)*sqrtf(w),s):1.f;
                marginal+=visible/16;
                float f=forward32(visible,visible,hidden,lane);
                int t=2+g/4;
                ll[t]=add(ll[t],f-logf(8.f));
            }
        }
        ll[1]=forward32(marginal,marginal,hidden,lane);
        for(int t=0;t<4;t++)Z[t]=add(Z[t],ll[t]+prior+corr);
    }
    if(lane==0)for(int t=0;t<4;t++)out[4*id+t]=Z[t];
}
"""
    Path('pose.cu').write_text(s)

def integrate(kernel,bank,E,F,n,K):
    ns,P=bank.shape[0]//5,5
    maps=tensor(bank)
    x,w=np.polynomial.hermite_e.hermegauss(n)
    gh=tensor(np.c_[x,np.log(w/np.sqrt(2*np.pi))+x*x/2])
    obs,init=map(np.stack,zip(*(prepare(e,f) for e,f in zip(E,F))))
    out=[]
    for lo in range(0,len(E),8):
        a=tensor(obs[lo:lo+8])
        b=tensor(init[lo:lo+8])
        z=torch.empty((len(a),3,ns,P,K,4),dtype=torch.float32,device='cuda')
        kernel(maps,a,b,gh,z,int(P*ns),int(K),int(n),int(z.numel()//4))
        out.append((torch.logsumexp(z,dim=-2)-np.log(K)).cpu().numpy())
    results=np.concatenate(out)
    results[(E[:,:,1].mean(1)<.1)|((obs[:,:,2]>0).sum(1)<3)]=0
    assert np.isfinite(results).all()
    return results

def run(tag,T,other,distance,E,F,seed):
    t=time.time()
    bank=fields(np.concatenate([T[:,None,:],other],axis=1),distance,seed)
    low=integrate(kernel,bank,E,F,3,720)
    print(tag,'coarse',time.time()-t,flush=True)
    z=integrate(kernel,bank,E,F,5,1440)
    np.savez_compressed(tag+'.npz',values=z,coarse=low)
    print(tag,'finished',time.time()-t,flush=True)

if __name__=='__main__':
    if 'photo' in sys.argv:
        from metrics import verify
        verify()
    if 'build' in sys.argv:build()
    kernel=compile_kernel()
    if 'sim' in sys.argv:
        maps=np.load('../uncertainty/sim_maps.npz')
        for b,name in enumerate(names):
            if name not in sys.argv:continue
            E=np.concatenate([np.load('../correlated/cases.npz')[name].reshape(-1,96,2),np.load('physical.npz')[name]])
            run(name,np.load('../perspective/'+name+'.npz')['terrain'],maps[name][0],np.load('sim_range.npz')[name],E,np.full(len(E),256/np.tan(np.deg2rad(24.5))),20122026+b)
    if 'photo' in sys.argv:
        for m in [15,16,17]:
            if str(m) not in sys.argv:continue
            T,E,F=inputs(m)
            run('apollo'+str(m),T,np.load(f'../uncertainty/map{m}.npz')['profiles'],np.load(f'range{m}.npz')['distance'],E,F,20122026+m)
