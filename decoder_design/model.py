"""Predict centered contributions to the frozen masked station decoder."""
import sys
sys.path.insert(0,'../horizon_design')
from frames import *

def evidence(P,B):
    z=old['temp']*np.logaddexp.reduce(2*(P[...,0]+4*B[...,0]),axis=-1)
    return z-z.mean(-1,keepdims=True)

def geometry(H):
    # For each hypothesized source and heading, match a 50 degree arc
    # to the best bearing of each candidate after constant/linear removal.
    view=H[:,0][:,(np.arange(72)[:,None]+np.arange(-5,5))%72]
    n=len(H)
    a=np.linspace(-1,1,10)
    centered=view-view.mean(-1,keepdims=True)
    slope=centered@a/(a@a)
    flat=centered-slope[...,None]*a
    def match(x):
        z=x.reshape(-1,10)
        d=(z*z).sum(1)
        return np.sqrt(np.maximum(0,(d[:,None]+d[None,:]-2*z@z.T)/10)
            .reshape(n,72,n,72).min(-1))
    u=match(centered)
    v=match(flat)
    strength=flat.std(-1)
    elevation=view.mean(-1)
    return np.stack([np.log1p(u),np.log1p(v),np.exp(-v/.5),np.exp(-u),
                     np.broadcast_to(np.log1p(strength[...,None]),u.shape),
                     np.broadcast_to(np.arcsinh(elevation[...,None]/5),u.shape)],-1)

def features(A,D,G,ids,pool):
    n=len(A)
    h=headings(n)
    p,w=state(A,D,ids,h,old['temp'])
    z=evidence(A[ids],D[ids])
    s=len(p)
    one=np.eye(s)[:,None,:]
    dist=np.abs(np.subtract.outer(pool,ids))*min(24,360/n)
    dist=np.minimum(dist,360-dist)
    close=np.exp(-dist/30)
    near=close@z/np.maximum(1.,close.sum(1,keepdims=True))
    past=z.mean(0)
    # source x requested frame x scored candidate
    basic=[one,one*close.max(1)[None,:,None],past[None,None,:],near[None],
           one*past[:,None,None],one*near.T[:,:,None]]
    g=np.einsum('sh,shacf->sacf',w,G[:,h[:,pool]])
    fields=basic+[g[...,i] for i in range(4)]+[one*g[...,i] for i in range(6)]
    X=np.stack(np.broadcast_arrays(*fields),-1)
    return p,z.sum(0),X-X.mean(2,keepdims=True)

def training():
    blocks=[]
    for m in train:
        groups,y,H,P,B=load(m)
        G=geometry(H)
        X=[];Y=[];initial=[]
        rng=np.random.default_rng(36198+m)
        for group,s in zip(groups,y):
            A,D=P[group],B[group]
            pool=shortlist(len(A))
            for r in range(13):
                k=0 if r==0 else 1+(r-1)%5
                chosen=[0,1]+list(rng.choice(pool,k,replace=False))
                future=[i for i in pool if i not in chosen]
                x=features(A,D,G,chosen,future)[2][s]
                y0=evidence(A[future],D[future])
                X.append(x);Y.append(y0)
                if r==0:initial.append((x,y0,s))
        blocks.append((np.concatenate(X).reshape(-1,X[0].shape[-1]),np.concatenate(Y).ravel(),initial))
    return blocks

def regress(blocks,l,d):
    X=np.concatenate([b[0] for b in blocks])[:,:d]
    y=np.concatenate([b[1] for b in blocks])
    scale=np.sqrt(np.mean(X**2,0)).clip(.001)
    X=X/scale
    return np.linalg.solve(X.T@X+np.eye(d)*l*len(y),X.T@y)/scale

def fit(blocks):
    cfg={}
    for name,d in [('history',6),('full',16)]:
        grid=[.0001,.001,.01,.1,1.,10.]
        losses=[]
        for l in grid:
            cv=[]
            for i,(x,y,_) in enumerate(blocks):
                b=regress(blocks[:i]+blocks[i+1:],l,d)
                cv.append(float(np.mean((y-x[:,:d]@b)**2)))
            losses.append(cv)
        l=grid[np.mean(losses,1).argmin()]
        b=regress(blocks,l,d)
        residual=[]
        for i,(_,_,initial) in enumerate(blocks):
            out=regress(blocks[:i]+blocks[i+1:],l,d)
            for x,y,s in initial:
                # Row 0 in the station axis is the true source.
                residual.append(np.roll(y-x[:,:,:d]@out,-s,axis=1))
        cfg[name]=dict(grid=grid,loss=losses,ridge=l,b=b.tolist(),residual=np.stack(residual).tolist())
    return cfg

if __name__=='__main__':
    cfg=fit(training())
    for k,c in cfg.items():print(k,c['ridge'],np.mean(c['loss'],1))
    Path('config.json').write_bytes((json.dumps(cfg)+'\n').encode())
