"""Run in multiscale/. The only fitting command uses even simulation groups."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'../dense')
import evaluate as e

lock=Path('ms.sha256')
def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        p=Path(name)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError(p)

# Pose support matches independent per-axis standard deviations of 30 m.
prior=np.array([.5,.125,.125,.125,.125])
# name, number of positions, scale (2 means both), reliability weighting
models={'sky':(1,0,0),'base':(1,0,0),'coarse':(1,1,0),
        'scale':(1,2,0),'position':(5,0,0),'skyPosition':(5,0,0),
        'noScale':(5,0,1),'noPosition':(1,2,1),'uniform':(5,2,0),'full':(5,2,1)}

def read(tag):
    a=np.load(f'ms{tag}.npz')
    g=a['ground'].astype(float)
    sky=a['pose'][...,0].copy()
    bad=a['vis']<.1
    sky[bad]=0
    g[bad]=0
    assert np.isfinite(g).all() and np.isfinite(sky).all()
    return sky,g

def design(data,name):
    sky,g=data
    n,s,r=models[name]
    v=g[:,:,:n,:,r,:]
    v=v.mean(3) if s==2 else v[:,:,:,s]
    x=np.concatenate([sky[:,:,:n,None],v[...,:2],v[...,2:].max(-1,keepdims=True)],3)
    if name.startswith('sky'):x[...,1:]=0
    return x

def score(x,w,grad=False):
    p=prior[:x.shape[2]]
    a=x@w+np.log(p/p.sum())
    z=np.logaddexp.reduce(a,axis=2)
    if not grad:return z
    return z,(np.exp(a-z[...,None])[...,None]*x).sum(2)

def fit(x,y):
    idx=np.arange(len(y)),y
    def loss(w):
        z,g=score(x,w,True)
        lp=z-np.logaddexp.reduce(z,axis=1)[:,None]
        err=np.exp(lp)
        err[idx]-=1
        return -lp[idx].mean()+.005*(w@w),(err[...,None]*g).sum((0,1))/len(y)+.01*w
    def solve(w):
        rate=1.
        f,g=loss(w)
        for i in range(300):
            trial=np.clip(w-rate*g,0,8)
            t,b=loss(trial)
            if t<=f+.001*g@(trial-w):
                w,f,g=trial,t,b
                if abs(w-np.clip(w-g,0,8)).max()<1e-6:break
                rate=min(rate*1.4,20.)
            else:rate*=.5
        return f,w
    return min([solve(np.array(w)) for w in [[1.,0.,0.,0.],[.8,.1,.05,1.]]],key=lambda t:t[0])[1].tolist()

def train():
    if lock.exists():raise RuntimeError('already frozen')
    data=tuple(map(np.concatenate,zip(*(read(i) for i in [0,2,4,6]))))
    y=np.tile(np.repeat(np.arange(12),6),4)
    cfg={}
    for name in models:
        x=design(data,name)
        scale=np.maximum(.01,np.sqrt(x[:,:,0].var(1).mean(0)))
        cfg[name]=dict(scale=scale.tolist(),w=fit(x/scale,y))
    Path('ms.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def evaluate(tag,cfg):
    batch=read(tag)
    if isinstance(tag,str):y=np.tile(np.repeat(np.arange(12),3),2)
    elif tag<8:y=np.repeat(np.arange(12),6)
    else:
        from contextlib import chdir
        with chdir('../dense'):y=e.load(tag)[1]
    a={}
    for name,b in cfg.items():
        x=design(batch,name)/b['scale']
        a[name]=e.score(score(x,b['w']),y)
    # Matched weights for counterfactuals.
    b=cfg['full']
    for name in ['noPosition','uniform','noScale']:
        a['fixed_'+name]=e.score(score(design(batch,name)/b['scale'],b['w']),y)
    return a,y

def report(cfg,real):
    tags=[15,16,17] if real else [1,3,5,7]
    data=[evaluate(i,cfg) for i in tags]
    pooled={k:np.concatenate([a[k] for a,y in data]) for k in data[0][0]}
    e.show('Apollo' if real else 'sim',pooled)
    for k in ['base','sky','uniform','noPosition','noScale']:
        e.paired(data,k)
    if real:
        for tag,(a,y) in zip(tags,data):
            e.show(tag,a)
            assert int(a['sky'][:,0].sum())=={15:113,16:93,17:299}[tag]
            assert int(a['base'][:,0].sum())=={15:126,16:85,17:298}[tag]
    else:
        pairs=[evaluate(f'p{i}',cfg)[0] for i in tags]
        for factor in (0,1,2):
            print('displacement multiplier',factor,'hits / 144 clear, log loss')
            for k in models:
                v=pooled[k][::2] if factor==1 else np.concatenate([a[k][:36] if factor==0 else a[k][36:] for a in pairs])
                print(k,int(v[:,0].sum()),round(v[:,1].mean(),4))
        print('occluded',[(k,int(pooled[k][1::2,0].sum())) for k in models])

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:verify()
    cfg=json.loads(Path('ms.json').read_text())
    report(cfg,False)
    if not sys.argv[1:]:report(cfg,True)
