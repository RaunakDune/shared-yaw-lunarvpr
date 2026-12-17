"""Integrate over full terrain field draws, attitude, position, scale and visibility."""
from pathlib import Path
import sys,time
import numpy as np
sys.path.insert(0,'../uncertainty')
from gpu import prepare,compile_kernel,tensor,torch
from apollo import inputs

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
