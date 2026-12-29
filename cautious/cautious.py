"""An image score that is less sure of itself.   python cautious.py choose | calibrate | score
   choose      laws compared on development ground
   calibrate LAW LEVEL QUIET      the chosen law fitted on calibration ground, writes cautious.json
   score SET MODE KIND...      Galatea2 with its old and its new image score on SET (test and film: those of ../galatea2. polar, fresh: new), writes data/cases_SET_MODE.csv
In ../galatea2 the log ratio of a place is a n^-p times the sum over n photographs of w (largest cosine - c turn - b), and a place without old photographs has the ratio one. So one number answers two questions: which of the places with old photographs, and whether it is one of them. Here they are answered apart.
Which one: the score of a place is g(n) times the sum over the photographs of log((1 - q) e^x + q) with x = a w (largest cosine - c turn - b - l mean).
  g(n)      `power`: n^-p.  `bounded`: 1 / (1 + k (n - 1)), which is what an error of every photograph plus one error common to all of them give. The sum cannot exceed that of 1 / k independent photographs
  mean      mean of the largest cosines of the photograph over all places with old photographs. `level` 0: l = 0
  q         chance that a single photograph says nothing. `quiet` 0: q = 0
Whether: the log odds that it is one of them are u + v s, where s is the log mean exponential of the scores less their mean, large if the photographs set one place apart. The mean ratio of the places with old photographs is made to have these odds.
Nobody knows how well the networks work on real photographs. So all numbers are fitted on a range that goes from photographs as rendered to photographs in which almost nothing can be recognized (shift.py), with a fifth of the weight each for: as rendered, one change, mix, hard, wreck. The terrain score, its factors, the networks and the factors of the sum stay as they were."""
import sys,json,os
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;G2=Path(os.environ.get('GALATEA2',H.parent/'galatea2')).resolve();sys.path.insert(0,str(G2))
import galatea2 as G
from galatea2 import Case,surprise,right,views,LISTS
KINDS=('tone','detail','frame','mix','hard','wreck');RANGE=dict(clean=.2,tone=.2/3,detail=.2/3,frame=.2/3,mix=.2,hard=.2,wreck=.2);NARROW=dict(clean=.5,tone=.125,detail=.125,frame=.125,mix=.125);MODES=G.MODES
def images(net,kind,terrain,mode):
    f=lambda n:next(p for p in (H/f'data/images_{n}.{kind}_{terrain}_{mode}.npz',G2/f'data/images_{n}_{terrain}_{mode}.npz') if p.exists() and (kind=='clean' or p.parent.parent==H));I=[(lambda z:{k:z[k] for k in z.files})(np.load(f(n))) for n in net.split('+')];return {k:np.mean([i[k] for i in I],0) if k.endswith(('_cosine','_weight')) else v for k,v in I[0].items()}
def load(terrain,net,kind,mode,draws=8,blocks=None,T={}):
    if (terrain,mode) not in T:t=np.load(next(d/f'data/terrain_{terrain}_{mode}.npz' for d in (H,G2) if (d/f'data/terrain_{terrain}_{mode}.npz').exists()));T[terrain,mode]={k:t[k] for k in t.files}
    t=T[terrain,mode];i=images(net,kind,terrain,mode);K=sorted({tuple(k.split('_')[:2]) for k in i},key=lambda k:(int(k[0]),int(k[1])));return [Case(k,t,i,t['bends'],t['zs'],mode,draws) for k in K if blocks is None or k[0] in blocks]
def growth(n,L):return n**-L['p'] if 'p' in L else 1/(1+L['k']*(n-1))
def quiet(x,L):
    import torch
    return torch.logaddexp(x+np.log(1-L['q']),torch.full_like(x,np.log(L['q']))) if L['q'] else x
def mean_cosine(c,M):
    """For every photograph the mean over the places with old photographs of the largest cosine."""
    import torch
    m=c.under(0.).amax(-1);k=np.flatnonzero(M) if c.own is None else np.flatnonzero(np.isin(c.own.cpu().numpy(),np.flatnonzero(M)));return m[torch.as_tensor(k,device=m.device)].mean(0)
def which(c,w,L,M):
    """Scores (draws, places) for the question which one."""
    import torch
    m_=c.m[L['c']] if L['c'] in c.m else c.under(L['c']);z=L['l']*mean_cosine(c,M) if L['l'] else torch.zeros(c.n,device=m_.device);o=[]
    f=lambda n,i:(lambda x:x if c.own is None else c.stations(x))(growth(n,L)*quiet(L['a']*(m_[:,i]-L['b']-z[i][None,:,None])*c.w[i][None,:,None],L))
    if len(np.unique(c.group))==c.n and len({len(i) for i in c.sets[w]})==1:          # every photograph has a heading of its own: once for all draws
        x=f(len(c.sets[w][0]),np.arange(c.n));u=torch.logsumexp(c.sun+c.bends[None,:,None],1);v=torch.logsumexp(x+u[None],-1)-torch.logsumexp(u,-1)[None];o=[v[:,torch.as_tensor(i,device=v.device)].sum(1) for i in c.sets[w]]
    else:
        for i in c.sets[w]:
            x=f(len(i),i);r=0
            for g in np.unique(c.group[i]):k=np.flatnonzero(c.group[i]==g);u=torch.logsumexp(c.sun[i[k]].sum(0)+c.bends[:,None],0);r=r+torch.logsumexp(x[:,k].sum(1)+u[None],1)-torch.logsumexp(u,0)
            o.append(r)
    return torch.stack(o).cpu().numpy().astype(float)
def whether(x,M,L):
    """Log ratios against a place without old photographs from the scores x (..., places). An old law has them already."""
    if 'u' not in L:return np.where(M,x,0.)
    y=x[...,M];t=np.logaddexp.reduce(y,-1,keepdims=True)-np.log(M.sum());return np.where(M,L['u']+L['v']*(t-y.mean(-1,keepdims=True))+x-t,0.)
def ratio(c,w,L,M):return whether(which(c,w,L,M),M,L)
class Batch(G.Batch):
    def __init__(s,cases):
        import torch
        super().__init__(cases);s.z={}
        for l in ('all','gone'):
            s.z[l]=torch.zeros(len(cases),s.w.shape[1],device='cuda')
            for r,c in enumerate(cases):s.z[l][r,:c.n]=mean_cosine(c,c.mask(l))
    def which(s,v,l,L):
        import torch
        x=growth(s.n[v],L)[:,None,None,None]*quiet(L['a']*(s.m[L['c']]-L['b']-L['l']*s.z[l][:,None,:,None])*s.w[:,None,:,None],L);S=torch.logsumexp
        if s.linked:m,U=s.of[v];return (S(torch.einsum('cgn,cpnh->cpgh',m,x)+U[:,None],-1)-S(U,-1)[:,None]).sum(-1)[:,None]
        return torch.einsum('cdn,cpn->cdp',s.of[v][0],S(x+s.u[:,None],-1)-S(s.u,-1)[:,None])
    def apart(s,v,l,L):
        """Log mean exponential of the scores and the same less their mean."""
        x=s.which(v,l,L);M=s.mask[l][:,None].float();K=M.sum(-1);t=(x+(M-1)*1e9).logsumexp(-1)-K.log();return t,t-(x*M).sum(-1)/K
    def closed(s,L):return np.array([s.loss(s.which(v,'all',L)) for v in s.V])
    def bits(s,L):
        """For every number of photographs the loss for: which one, one of them (it is), one of them (it is not)."""
        import torch
        o=[];f=torch.nn.functional.softplus
        for v in s.V:(t,a),(p,b)=s.apart(v,'all',L),s.apart(v,'gone',L);y,z=(L['u']+L['v']*a,L['u']+L['v']*b) if 'u' in L else (t,p);o.append([s.loss(s.which(v,'all',L)),float(f(-y).mean())/np.log(2),float(f(z).mean())/np.log(2)])
        return np.array(o)
def fit(B,W,law,level,quiet_,C=G.C_):
    """First the numbers for which one: smallest mean loss over the batches B with weights W and over numbers of photographs, c and q from their lists. Then u and v."""
    import torch
    from scipy.optimize import minimize
    best=None
    def go(c,q,best):
        def make(v):L=dict(a=float(np.exp(v[0])),b=float(v[1]),c=c,l=float(v[3]) if level else 0.,q=q);L['p' if law=='power' else 'k']=float(v[2]) if law=='power' else float(np.exp(v[2]));return L
        x=best[1] if best else np.array([np.log(9.),.2,.7 if law=='power' else np.log(.4)]+[.3]*level);d=np.diag([.4,-.06,.2 if law=='power' else .7]+[.2]*level);r=minimize(lambda v:sum(w*b.closed(make(v)).mean() for b,w in zip(B,W)),x,method='Nelder-Mead',options=dict(xatol=1e-2,fatol=5e-4,maxiter=150,initial_simplex=np.vstack([x,x+d])));return (r.fun,r.x,c,q,make(r.x)) if best is None or r.fun<best[0]-1e-4 else best
    for c in C:best=go(c,.5*quiet_,best)
    if quiet_:
        for q in (.2,.8,.9):best=go(best[2],q,best)
    L=best[4];X=[];y=[];w=[]
    for b,g in zip(B,W):
        for v in b.V:
            for l in ('all','gone'):a=b.apart(v,l,L)[1].reshape(-1).cpu().numpy().astype(float);X.append(a);y.append(np.full(len(a),l=='all'));w.append(np.full(len(a),g/len(b.V)/len(a)/2))
    X,y,w=map(np.concatenate,(X,y,w));f=lambda v:float((w*np.logaddexp(0,np.where(y,-1,1)*(v[0]+v[1]*X))).sum());r=minimize(f,[0.,.5],method='BFGS');L['u'],L['v']=map(float,r.x);return L,best[0],f(r.x)/np.log(2)
def elsewhere(R,M,t):
    """Bits lost and the chance of elsewhere, when half of the prior is for a place without old photographs and the other half is shared evenly by those with some. R: log ratios (draws, places). M: places with old photographs. The right answer is elsewhere if place t has none."""
    S=np.concatenate([R[:,M]+np.log(.5/M.sum()),np.full((len(R),1),np.log(.5))],1);k=int(M[:t].sum()) if t>=0 and M[t] else -1;return float(np.mean([surprise(x,k) for x in S])),float(np.mean(np.exp(S[:,-1]-np.logaddexp.reduce(S,1))))
def compare(terrain,mode,kind,P,L,draws=40):
    """Rows with hits and bits for every case, number of photographs and list. P: numbers of ../galatea2. L: new law."""
    rows=[];OLD=old(P);film=terrain in ('film','fresh')
    for c in load(terrain,'A+C',kind,mode,draws):
        seen=np.ones(c.places,bool) if c.own is None else np.isin(np.arange(c.places),c.own.cpu().numpy())
        for w in views([c]):
            n=np.array([len(i) for i in c.sets[w]],float)[:,None];f=P['terrain sky'];T=f[0]*n**-f[1]*c.T[w]['sky']
            for l in LISTS if not film else ('all','gone') if c.t>=0 and seen[c.t] else ('all',):
                M=seen&c.mask(l);I0,I1=ratio(c,w,OLD,M),ratio(c,w,L,M);g=P['both'];S={'terrain':T,'old images':I0,'new images':I1,'Galatea2':g[0]*T+g[1]*I0,'new Galatea2':g[0]*T+g[1]*I1};d=dict(set=terrain,kind=kind,mode=mode,photographs=w,old_photographs=l,block=c.key[0],place=c.t,where=c.where,places=c.places,number=c.n,sky=int((c.columns>0).sum()),change=c.kind,distance=round(c.distance,1),elevation=c.elevation,seen=int(c.t>=0 and M[c.t]),albums=int(M.sum()))
                for k,v in S.items():d.update({'hit '+k:round(float(np.mean([right(x,c.t) for x in v])),4) if c.t>=0 else '','bits '+k:round(float(np.mean([surprise(x,c.t) for x in v])),4) if c.t>=0 else ''})
                for k,v in (('old',I0),('new',I1)):a,b=elsewhere(v,M,c.t);d.update({f'open bits {k}':round(a,4),f'elsewhere {k}':round(b,5)})
                rows.append(d)
    return rows
def old(P):return dict(zip('abcp',P['images']),l=0.,q=0.)
VARIANTS=[('power',0,0),('bounded',0,0),('power',1,1),('bounded',0,1),('bounded',1,1)]
if __name__=='__main__':
    MODE=sys.argv[1];NET='A+C';CF=json.loads((G2/'galatea2.json').read_text());assert not any(CF[m]['miss'] for m in ('documents','panorama'));r3=lambda L:{k:round(v,3) for k,v in L.items()}
    if MODE=='choose':
        for m in MODES:
            B={k:Batch(load('develop',NET,k,m,4)) for k in RANGE};P=B['clean'].mask['all'].shape[1]
            def tell(name,L):
                T={k:B[k].bits(L) for k in RANGE};a,b=(sum(RANGE[k]*x for k,x in ((k,f(T[k])) for k in RANGE)) for f in (lambda t:t[:,0].mean(),lambda t:t[:,1:].mean()));print('%-28s which %.3f whether %.3f'%(name,a,b),'\n      which, by quality',{k:round(float(t[:,0].mean()),2) for k,t in T.items()},'\n      whether, by quality',{k:round(float(t[:,1:].mean()),2) for k,t in T.items()},'\n      which, by number of photographs: as rendered',T['clean'][:,0].round(2).tolist(),'mix',T['mix'][:,0].round(2).tolist(),'hard',T['hard'][:,0].round(2).tolist(),'\n     ',r3(L),flush=True)
            print(m,'log loss in bits for the question which one of the places with old photographs, and whether it is one of them. Silence: %.2f and 1'%np.log2(P));tell('as in ../galatea2',old(CF[m]))
            for v in VARIANTS:tell('%s, level %d, quiet %d'%v,fit([B[k] for k in RANGE],list(RANGE.values()),*v,C=(.06,.13,.2))[0])
            tell('bounded, 1, 1, narrow range',fit([B[k] for k in NARROW],list(NARROW.values()),'bounded',1,1,C=(.06,.13,.2))[0])
    if MODE=='calibrate':
        law,level,q_=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);out={'law':[law,level,q_]}
        for m in MODES:
            B={k:Batch(load('calibrate',NET,k,m,8)) for k in RANGE};L,a,b=fit(list(B.values()),list(RANGE.values()),law,level,q_);out[m]=L;print(m,'which %.3f whether %.3f'%(a,b),r3(L));f=lambda L,b:(lambda t:(round(float(t[:,0].mean()),2),round(float(t[:,1:].mean()),2)))(b.bits(L));print('   which, whether by quality, as in ../galatea2',{k:f(old(CF[m]),b) for k,b in B.items()});print('   which, whether by quality, now              ',{k:f(L,b) for k,b in B.items()},flush=True)
        (H/'cautious.json').write_text(json.dumps(out,indent=1)+'\n')
    if MODE=='score':
        import csv
        N=json.loads((H/'cautious.json').read_text());S,m=sys.argv[2:4];R=[r for k in sys.argv[4:] or ['clean'] for r in compare(S,m,k,CF[m],N[m])]
        with open(H/f'data/cases_{S}_{m}.csv','w',newline='') as f:o=csv.DictWriter(f,R[0]);o.writeheader();o.writerows(R)
        print(S,m,len(R),'rows')
