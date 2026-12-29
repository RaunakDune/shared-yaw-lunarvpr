"""The image score of ../cautious with one more fact: how far the direction of the Sun has turned since the old photographs of a place were taken.
Both Suns are known from the time of the visits. With h rising from 0 at 15 degrees to 1 at 45, a cosine of a place counts as cosine + d h, and the factor a as a (1 - e h). d = e = 0 is the score of ../cautious.
Fit: as in ../cautious on a range of quality, here on two sets of visits with the same weight, the calibration ground of ../galatea2 (`calibrate`, Suns of the same hours, a neighboring day or any hour) and the same stations under Suns at least 30 degrees apart (`moved`). In both sets the right place has a turned Sun more or less often than the wrong ones. That must not be learned. So the log of this ratio, counted in bins of the turn, is added to the scores during the fit and left out afterwards."""
import sys,json,os
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;CA=Path(os.environ.get('CAUTIOUS',H.parent/'cautious')).resolve();G2=Path(os.environ.get('GALATEA2',H.parent/'galatea2')).resolve();sys.path[:0]=[str(CA),str(G2)]
import cautious as C,galatea2 as G,torch
from galatea2 import surprise,right,views,LISTS
DIRS=[H/'data',CA/'data',G2/'data'];RANGE=C.RANGE;MODES=('documents','panorama');BINS=(0,15,30,45,60,181)
GROUND={'calibrate':G2/'data_','moved':H/'data_','polar':CA/'polar/data_','test':G2/'data_','develop':G2/'data_','turned':H/'test/turned_','natural':H/'test/natural_'}
def find(name):return next(d/name for d in DIRS if (d/name).exists())
def images(net,kind,terrain,mode):
    f=lambda n:next(p for d in DIRS for p in ([d/f'images_{n}.{kind}_{terrain}_{mode}.npz']+([d/f'images_{n}_{terrain}_{mode}.npz'] if kind=='clean' else [])) if p.exists());I=[(lambda z:{k:z[k] for k in z.files})(np.load(f(n))) for n in net.split('+')];return {k:np.mean([i[k] for i in I],0) if k.endswith(('_cosine','_weight')) else v for k,v in I[0].items()}
def suns(terrain,mode,b,n,S={}):
    k=(terrain,mode,b)
    if k not in S:D=Path(str(GROUND[terrain])+mode);S[k]=[np.array([float(np.load(D/f'{a}{b}_{j}.npz')['sun'][0]) for j in range(n)]) for a in ('query/obs','map/ref')]
    return S[k]
def load(terrain,net,kind,mode,draws=8,blocks=None,T={}):
    if (terrain,mode) not in T:t=np.load(find(f'terrain_{terrain}_{mode}.npz'));T[terrain,mode]={k:t[k] for k in t.files}
    t=T[terrain,mode];i=images(net,kind,terrain,mode);K=sorted({tuple(k.split('_')[:2]) for k in i},key=lambda k:(int(k[0]),int(k[1])));o=[]
    for k in K:
        if blocks is not None and k[0] not in blocks:continue
        c=G.Case(k,t,i,t['bends'],t['zs'],mode,draws);n=len(i[f'{k[0]}_{k[1]}_cosine'])
        if terrain in GROUND:a,r=suns(terrain,mode,k[0],n);c.turn=abs((a[c.t]-r+180)%360-180)
        else:c.turn=np.zeros(n)          # film: old and new photographs of one landing
        c.h=torch.as_tensor(np.clip((c.turn-15)/30,0,1),device='cuda').float();o.append(c)
    return o
def shifted(c,cc,L):
    """Cosines under 180 headings, moved by the turn of the Sun, and the factors of the places."""
    m=c.m[cc] if cc in c.m else c.under(cc);return m+L.get('d',0.)*c.h[:,None,None],L['a']*(1-L.get('e',0.)*c.h)
def which(c,w,L,M):
    m_,a=shifted(c,L['c'],L)
    if L['l']:k=np.flatnonzero(M) if c.own is None else np.flatnonzero(np.isin(c.own.cpu().numpy(),np.flatnonzero(M)));z=L['l']*shifted(c,0.,L)[0].amax(-1)[torch.as_tensor(k,device='cuda')].mean(0)
    else:z=torch.zeros(c.n,device='cuda')
    x=C.quiet(a[:,None,None]*(m_-L['b']-z[None,:,None])*c.w[None,:,None],L);o=[];f=lambda n,i:(lambda y:y if c.own is None else c.stations(y))(C.growth(n,L)*x[:,i])
    if len(np.unique(c.group))==c.n and len({len(i) for i in c.sets[w]})==1:y=f(len(c.sets[w][0]),np.arange(c.n));u=torch.logsumexp(c.sun+c.bends[None,:,None],1);v=torch.logsumexp(y+u[None],-1)-torch.logsumexp(u,-1)[None];o=[v[:,torch.as_tensor(i,device='cuda')].sum(1) for i in c.sets[w]]
    else:
        for i in c.sets[w]:
            y=f(len(i),i);r=0
            for g in np.unique(c.group[i]):k=np.flatnonzero(c.group[i]==g);u=torch.logsumexp(c.sun[i[k]].sum(0)+c.bends[:,None],0);r=r+torch.logsumexp(y[:,k].sum(1)+u[None],1)-torch.logsumexp(u,0)
            o.append(r)
    return torch.stack(o).cpu().numpy().astype(float)
def ratio(c,w,L,M):return C.whether(which(c,w,L,M),M,L)
def offsets(cases):
    """Log of how much more often a turn falls into its bin at the right place than at the wrong ones. (cases, places), minus infinity where the right place never has it."""
    B=np.stack([np.digitize(c.turn,BINS)-1 for c in cases]);t=np.array([c.t for c in cases]);r=np.arange(len(cases));R=np.bincount(B[r,t],minlength=5)/len(cases);W=(np.bincount(B.ravel(),minlength=5)-np.bincount(B[r,t],minlength=5))/(B.size-len(cases))
    with np.errstate(divide='ignore',invalid='ignore'):o=np.log(R)-np.log(W)
    return np.maximum(o,-1e4)[B]
class Batch(C.Batch):
    def __init__(s,cases):super().__init__(cases);s.h=torch.stack([c.h for c in cases]);s.off=torch.as_tensor(offsets(cases),device='cuda').float();s.m0=torch.stack([torch.nn.functional.pad(c.m[0.].amax(-1),(0,s.w.shape[1]-c.n)) for c in cases])
    def which(s,v,l,L):
        d=L.get('d',0.)*s.h;M=s.mask[l].float();z=((s.m0+d[:,:,None])*M[:,:,None]).sum(1)/M.sum(1)[:,None];a=(L['a']*(1-L.get('e',0.)*s.h))[:,:,None,None]
        x=C.growth(s.n[v],L)[:,None,None,None]*C.quiet(a*(s.m[L['c']]+d[:,:,None,None]-L['b']-L['l']*z[:,None,:,None])*s.w[:,None,:,None],L);S=torch.logsumexp
        if s.linked:m,U=s.of[v];return (S(torch.einsum('cgn,cpnh->cpgh',m,x)+U[:,None],-1)-S(U,-1)[:,None]).sum(-1)[:,None]
        return torch.einsum('cdn,cpn->cdp',s.of[v][0],S(x+s.u[:,None],-1)-S(s.u,-1)[:,None])
    def closed(s,L):return np.array([s.loss(s.which(v,'all',L)+s.off[:,None]) for v in s.V])
def fit(B,W,turn=True,C_=(.06,.13,.2),QS=(.2,.5,.8,.9)):
    """Numbers for which one, then u and v. B: batches, W: their weights. turn: d and e are free."""
    from scipy.optimize import minimize
    best=None
    def go(c,q,best):
        def make(v):
            L=dict(a=float(np.exp(v[0])),b=float(v[1]),c=c,l=float(v[3]),q=q,k=float(np.exp(v[2])))
            if turn:L.update(d=float(v[4]),e=float(1-np.exp(v[5])))
            return L
        x=best[1] if best else np.array([np.log(11.),0.,np.log(.25),1.]+[.05,-.2]*turn);d=np.diag([.4,-.06,.7,.2]+[.06,-.3]*turn);r=minimize(lambda v:sum(w*b.closed(make(v)).mean() for b,w in zip(B,W)),x,method='Nelder-Mead',options=dict(xatol=1e-2,fatol=5e-4,maxiter=260,initial_simplex=np.vstack([x,x+d])));return (r.fun,r.x,c,q,make(r.x)) if best is None or r.fun<best[0]-1e-4 else best
    for c in C_:best=go(c,.5,best)
    for q in QS:
        if q!=.5:best=go(best[2],q,best)
    L=best[4];X=[];y=[];w=[]
    for b,g in zip(B,W):
        for v in b.V:
            for l in ('all','gone'):a=b.apart(v,l,L)[1].reshape(-1).cpu().numpy().astype(float);X.append(a);y.append(np.full(len(a),l=='all'));w.append(np.full(len(a),g/len(b.V)/len(a)/2))
    X,y,w=map(np.concatenate,(X,y,w));f=lambda v:float((w*np.logaddexp(0,np.where(y,-1,1)*(v[0]+v[1]*X))).sum());r=minimize(f,[0.,.5],method='BFGS');L['u'],L['v']=map(float,r.x);return L,best[0],f(r.x)/np.log(2)
