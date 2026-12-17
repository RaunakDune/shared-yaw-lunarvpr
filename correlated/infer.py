"""Reuse the frozen uncertainty model's quadrature and attitude proposal."""
from pathlib import Path
import sys, time
import numpy as np
sys.path.insert(0,'../uncertainty')
from gpu import compile_kernel,score
from apollo import inputs

names=['Imbrium','Tranquillitatis','far_n','far_s','north','south']

def build():
    s=Path('../uncertainty/pose.cu').read_text(encoding='utf-8-sig')
    i=s.index('extern "C"')
    s=s[:i]+Path('visibility.cuh').read_text(encoding='utf-8-sig')+'\n'+s[i:]
    s=s.replace('float Z=-1.e30f,W=-1.e30f,peak=-1.e30f,ml=-1.e30f;', 'float Z[4]={-1.e30f,-1.e30f,-1.e30f,-1.e30f};')
    s=s[:s.index('        // Student-t')]+"""
        float ll[4];
        variants(e,w,s,lane,ll);
        float prior=-.5f*((pp+12)*(pp+12)/81+rr*rr/36);
        float corr=gh[2*i+1]+gh[2*j+1]-logf(l*c);
        for(int t=0;t<4;t++)Z[t]=add(Z[t],ll[t]+prior+corr);
    }
    if(lane==0)for(int t=0;t<4;t++)out[4*id+t]=Z[t];
}
"""
    Path('pose.cu').write_text(s)

def integrate(kernel,bank,E,F,n,K):
    # All four channels here need log-sum-exp over heading.
    from gpu import prepare,tensor,torch
    ns,P,_=bank.shape
    maps=tensor(bank)
    x,w=np.polynomial.hermite_e.hermegauss(n)
    gh=tensor(np.c_[x,np.log(w/np.sqrt(2*np.pi))+x*x/2])
    obs,init=map(np.stack,zip(*(prepare(e,f) for e,f in zip(E,F))))
    out=[]
    for lo in range(0,len(E),16):
        a=tensor(obs[lo:lo+16])
        b=tensor(init[lo:lo+16])
        z=torch.empty((len(a),3,ns,P,K,4),dtype=torch.float32,device='cuda')
        kernel(maps,a,b,gh,z,int(P*ns),int(K),int(n),int(z.numel()//4))
        out.append((torch.logsumexp(z,dim=-2)-np.log(K)).cpu().numpy())
    results=np.concatenate(out)
    results[(E[:,:,1].mean(1)<.1)|((obs[:,:,2]>0).sum(1)<3)]=0
    assert np.isfinite(results).all()
    return results

def run(tag,T,other,E,F):
    bank=np.concatenate([T[:,None,:],other],axis=1)
    t=time.time()
    z=integrate(kernel,bank,E,F,5,1440)
    low=integrate(kernel,bank,E,F,3,720)
    np.savez_compressed(tag+'.npz',values=z,coarse=low)
    print(tag,time.time()-t,flush=True)

if __name__=='__main__':
    if 'photo' in sys.argv:
        from metrics import verify
        verify()
    build()
    kernel=compile_kernel()
    if 'sim' in sys.argv:
        cases=np.load('cases.npz')
        maps=np.load('../uncertainty/sim_maps.npz')
        for name in names:
            E=cases[name].reshape(-1,96,2)
            run(name,np.load('../perspective/'+name+'.npz')['terrain'],maps[name][0],E,np.full(len(E),256/np.tan(np.deg2rad(24.5))))
    if 'photo' in sys.argv:
        for m in [15,16,17]:
            T,E,F=inputs(m)
            run('apollo'+str(m),T,np.load(f'../uncertainty/map{m}.npz')['profiles'],E,F)
