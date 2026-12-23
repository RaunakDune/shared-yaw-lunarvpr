"""Simulation-only calibration and locked three-way station predictions."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
train=[0,1,3,5,7,9]
test=[2,4,6,8,10,11]
grid=[0,.25,.5,1,2,4,8,16,32,64]

def evidence(x):
    return (np.logaddexp.reduce(24*x,axis=-1)-np.log(16))/24

def load(m):
    a=np.load(f'run{m}.npz')
    h=a['data'].astype(float)
    assert np.all(np.sort(a['split'])==np.arange(8))
    assert sorted(a['split'][:,6:].ravel())==list(range(8))
    assert h.shape[2:]==(4,72) and np.isfinite(h).all()
    if m<12:
        src=np.load(f'../neighborhoods/block{m}.npz')
        U=16*src['U'].astype(float)
        gt=src['pos']-src['xy'][src['y']]
    else:
        src=np.load(f'../inverse/prior{m}.npz')
        U=src['U']
        gt=None
    y=src['y']
    assert U.shape==h.shape[:2]
    pos=h[...,:4].reshape(*h.shape[:3],2,2)
    var=h[...,4:6]
    assert np.min(var)>=0
    wt=1/(var+8)
    x=(pos*wt[...,None]).sum(-2)/wt.sum(-1)[...,None]
    np.testing.assert_allclose(x,h[...,6:8],atol=5e-6)
    gap=np.linalg.norm(pos[...,0,:]-pos[...,1,:],axis=-1)
    spread=np.sqrt(var.mean(-1))
    features=np.stack([gap,spread],-1)
    scores=h[...,8:].reshape(*h.shape[:3],2,2,16)
    fit=evidence(scores[...,0,:])
    pred=evidence(scores.sum(-2))-fit
    return dict(U=U,y=y,x=x,features=features,gt=gt,fit=fit,pred=pred)

def logp(z):
    a=z-z.max(1,keepdims=True)
    return a-np.log(np.exp(a).sum(1,keepdims=True))

def truth(d):
    i=np.arange(len(d['y']))
    t=i,d['y']
    error=np.linalg.norm(d['x'][t]-d['gt'][:,None],axis=-1)
    return d['features'][t].reshape(-1,2), (error<=5).ravel().astype(float)

def calibrator(scenes):
    x,y=[np.concatenate(a) for a in zip(*(truth(d) for d in scenes))]
    mu=x.mean(0);sd=x.std(0).clip(.0001)
    X=np.c_[np.ones(len(x)),(x-mu)/sd]
    # Exact active-set enumeration for two nonpositive slopes.
    best=np.inf
    for active in [[0],[0,1],[0,2],[0,1,2]]:
        V=X[:,active]
        w=np.zeros(len(active))
        penalty=np.diag([0]+[1]*(len(w)-1))
        for _ in range(30):
            p=1/(1+np.exp(-V@w))
            step=np.linalg.solve((V.T*(p*(1-p)))@V+penalty,V.T@(p-y)+penalty@w)
            w-=step
            if abs(step).max()<1e-9:break
        loss=np.sum(np.logaddexp(0,V@w)-y*(V@w))+.5*w@penalty@w
        if (w[1:]<=0).all() and loss<best:
            best=loss;coef=np.zeros(3);coef[active]=w
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),base=float(y.mean()))

def probability(X,c):
    z=(X-c['mu'])/c['sd']
    return 1/(1+np.exp(-c['coef'][0]-z@c['coef'][1:]))

def reliability(data):
    c=calibrator(data)
    x=np.concatenate([truth(d)[0] for d in data])
    c.update(cut=float(np.quantile(probability(x,c),.75)),gap=float(np.quantile(x[:,0],.25)),
             spread=float(np.quantile(x[:,1],.25)))
    return c

def inputs(d,c):
    p=probability(d['features'],c)
    g=p>=c['cut']
    delta=d['pred'][...,1]-d['pred'][...,0]
    masks=dict(selective=g,all=np.ones_like(p),agreement=d['features'][...,0]<=c['gap'],
               uncertainty=d['features'][...,1]<=c['spread'],soft=p,rejected=~g)
    z={k:(v*delta).mean(-1) for k,v in masks.items()}
    z['abs_fixed']=d['pred'][...,0].mean(-1)
    z['abs_all']=d['pred'][...,1].mean(-1)
    z['abs_gated']=z['abs_fixed']+z['selective']
    return p,g,z

def fit():
    assert not Path('freeze.sha256').exists()
    scenes=[load(m) for m in train]
    oof=[];prob=[];target=[]
    for i,d in enumerate(scenes):
        c=reliability(scenes[:i]+scenes[i+1:])
        X,y=truth(d)
        prob.extend(probability(X,c));target.extend(y)
        oof.append(inputs(d,c)[2])
    c=reliability(scenes)
    print(c,'OOF Brier',np.mean((np.array(prob)-target)**2))
    U,y=[np.concatenate([d[k] for d in scenes]) for k in ['U','y']]
    coeff={}
    for name in oof[0]:
        a=np.concatenate([v[name] for v in oof])
        loss=[float(-logp(U+w*a)[np.arange(len(y)),y].mean()) for w in grid]
        coeff[name]=dict(loss=loss,w=grid[np.argmin(loss)],positive=grid[1+np.argmin(loss[1:])])
        print(name,coeff[name]['w'],np.round(loss,4))
    cfg=dict(reliability=c,coeff=coeff,grid=grid)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

def evaluate(ms,tag):
    verify()
    cfg=json.load(open('config.json'))
    decisions=[];folds=[]
    for m in ms:
        d=load(m)
        U,y=d['U'],d['y']
        p,g,z=inputs(d,cfg['reliability'])
        w=cfg['coeff']['selective']['positive']
        models={'baseline':U}
        for k,v in z.items():
            models[k]=U+cfg['coeff'][k]['w']*v
            models[k+'_matched']=U+w*v
        for k,v in models.items():
            for j,(l,t) in enumerate(zip(logp(v),y)):
                q=np.exp(l);i=q.argmax() if sum(l==l.max())==1 else -1
                decisions.append(dict(region=m,group=j,station=t,method=k,choice=i,hit=int(i==t),
                          loss=-l[t],brier=1-2*q[t]+q@q,confidence=q.max()))
        for j,t in enumerate(y):
            for f in range(4):
                ix=j,t,f
                x=d['x'][ix]
                error=np.linalg.norm(x-d['gt'][j]) if m<12 else ''
                folds.append(dict(region=m,group=j,station=t,fold=f,gap=d['features'][ix][0],
                    spread=d['features'][ix][1],prob=p[ix],accept=int(g[ix]),east=x[0],north=x[1],
                    error=error,center=d['pred'][ix][0],fused=d['pred'][ix][1]))
    for name,rows in [(tag,decisions),(tag+'_folds',folds)]:
        with open(name+'.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader();w.writerows(rows)

if __name__=='__main__':
    if sys.argv[1:]==['train']:fit()
    else:
        evaluate(test,'simulation')
        evaluate([15,16,17],'apollo')
