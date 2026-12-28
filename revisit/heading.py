"""Old photographs under one heading. All photographs of a linked group turn together, so each new photograph may only be compared with old ones taken in the same direction.   python heading.py fit VIEWS FACTS PAIRS      fits a, b, c on development ground
Log ratio of a place for one heading: a times the mean over the new photographs of (largest cosine to an old photograph, less c for every 30 degrees by which their azimuths differ beyond 15, less b). The headings of every group are averaged with the prior from the Sun."""
import sys
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;dev='cuda'
def pick(n,which):k={'all':n,'six':6,'three':3,'one':1}[which];return np.arange(n) if k>=n else np.unique(np.rint(np.arange(k)*n/k).astype(int))
class Images:
    def __init__(s,facts,pairs,views):
        Q=np.load(HERE/f'data/facts_{facts}.npz');C=np.load(HERE/f'data/pairs_{pairs}.npz');s.key=[(int(b),int(j)) for b,j in zip(Q['block'],Q['site'])];assert s.key==[(int(b),int(j)) for b,j in zip(C['block'],C['site'])];n=C['cosine'].shape[1];G=[]
        for r in range(len(s.key)):v=pick(int(Q['photographs'][r]),views);G.append((v,Q['group'][r][v].astype(int)))
        P=max(len(v) for v,_ in G);q=np.full((len(G),n,P,24),np.nan,'f4');yaw=np.zeros((len(G),P),'f4');bends=torch.as_tensor(Q['bends'],device=dev).float();sun=torch.zeros(len(G),P,len(bends),180,device=dev);s.use=torch.zeros(len(G),P,device=dev);s.same=torch.zeros(len(G),P,P,device=dev)          # same[r,k,i]: photograph i belongs to group k
        for r,(v,g) in enumerate(G):
            q[r,:,:len(v)]=C['cosine'][r][:,v];yaw[r,:len(v)]=Q['yaw'][r][v];sun[r,:len(v)]=torch.as_tensor(Q['sun'][r][v],device=dev);s.use[r,:len(v)]=1/len(v)
            for k,a in enumerate(np.unique(g)):s.same[r,k,:len(v)]=torch.as_tensor((g==a).astype('f4'),device=dev)
        s.q=torch.as_tensor(q,device=dev);yaw=torch.as_tensor(yaw,device=dev);old=torch.as_tensor(C['yaw'],device=dev).float();h=torch.arange(0,360,2.,device=dev);s.sun=torch.logsumexp(torch.einsum('rki,ribh->rkbh',s.same,sun)+bends[None,None,:,None],2);s.far=((((old[:,:,None,None,:]-yaw[:,None,:,None,None]-h[None,None,None,:,None]+180)%360-180).abs()-15).clamp_min(0)/30).half();s.n=n
    def free(s):
        """Mean over the new photographs of the largest cosine to any old photograph (cases, places)."""
        return (torch.nan_to_num(s.q,nan=-9.).amax(-1)*s.use[:,None]).sum(-1).cpu().numpy().astype(float)
    def shared(s,a,b,c):
        """Log ratios (cases, places)."""
        m=torch.stack([torch.nan_to_num(s.q[r][:,:,None]-c*s.far[r],nan=-9.).amax(-1) for r in range(len(s.q))]);x=torch.einsum('rki,rpih->rpkh',s.same,a*(m-b)*s.use[:,None,:,None])+s.sun[:,None];return (torch.logsumexp(x,-1)-torch.logsumexp(s.sun,-1)[:,None]).sum(-1).cpu().numpy().astype(float)
if __name__=='__main__':
    from fuse import masks,surprise,right,LISTS
    from scipy.optimize import minimize
    I=Images(sys.argv[3],sys.argv[4],sys.argv[2]);t=np.array([j for b,j in I.key]);M=masks(I.key,I.n);n=len(t);see=lambda s:' '.join('%d %.2f'%(right(np.where(M[w],s,0),t).sum(),surprise(np.where(M[w],s,0),t).mean()) for w in LISTS)
    for name in ('any old photograph','shared heading'):
        F=I.free();g=(lambda p:I.shared(np.exp(p[0]),p[1],np.exp(p[2]))) if name[0]=='s' else (lambda p:np.exp(p[0])*(F-p[1]));f=lambda p:(lambda s:np.mean([surprise(np.where(M[w],s,0),t).mean() for w in LISTS]))(g(p));best=min((minimize(f,[np.log(a),.6,np.log(.2)],method='Nelder-Mead',options=dict(maxiter=300,xatol=1e-3,fatol=1e-4)) for a in (20.,60.)),key=lambda r:r.fun);p=best.x;print('%-20s'%name,'a %.2f b %.4f c %.4f'%(np.exp(p[0]),p[1],np.exp(p[2])),'mean %.3f bits'%best.fun,'| all, half, gone:',see(g(p)),'of',n,flush=True)
