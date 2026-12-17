"""Run from dense/. Only the fit command estimates parameters."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

lock=Path('freeze.sha256')
def digest(name):
    p=Path(name)
    if not p.exists():p=Path(str(name).replace('TerrainPose','dem_pose'))
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        if digest(name)!=h:raise ValueError(name)

def load(m):
    d=np.load(f'evidence{m}.npz')
    if m<8:y=np.repeat(np.arange(12),6)
    else:
        folder=Path('../TerrainPose' if m==15 else f'../apollo{m}')
        labels=np.load(folder/('labels.npz' if m==15 else 'validation.npz'))
        sites=np.load(folder/'maps.npz')['station']
        if m!=15:assert np.array_equal(sites,labels['sites'])
        y=np.array([list(sites).index(i) for i in labels['station']])
    v=d['views']
    x=np.concatenate([np.broadcast_to(d['sky'][...,None,None],v.shape[:3]+(1,)),v[...,:3]],3)
    x-=x.mean(1,keepdims=True)
    x[d['vis']<.1]=0
    assert np.isfinite(x).all() and len(x)==len(y)
    return x,y,v[:,:,0,3:5]

def fit(x,y,channels):
    w=np.zeros(4)
    for _ in range(60):
        prev=w.copy()
        for j in channels:
            w[j]=0
            base=x@w
            f=x[:,:,j]
            target=f[np.arange(len(y)),y].mean()
            lo,hi=0.,8.
            for _ in range(32):
                a=(lo+hi)/2
                z=base+a*f
                p=np.exp(z-z.max(1,keepdims=True))
                g=((p*f).sum(1)/p.sum(1)).mean()-target+.01*a
                if g>0:hi=a
                else:lo=a
            w[j]=lo
        if np.max(abs(w-prev))<1e-7:break
    return w.tolist()

def train():
    if lock.exists():raise ValueError('already frozen')
    x,y,_=map(np.concatenate,zip(*(load(i) for i in range(0,8,2))))
    x=x[:,:,0]
    scale=np.maximum(.01,np.sqrt((x*x).mean((0,1))))
    x=np.clip(x/scale,-5,5)
    models=dict(sky=[0],ridge=[0,1],rim=[0,2],light=[0,3],full=[0,1,2,3])
    weights={k:fit(x,y,c) for k,c in models.items()}
    weights['rotated']=weights['full']
    Path('fit.json').write_bytes((json.dumps(dict(scale=scale.tolist(),weights=weights),indent=2)+'\n').encode())

def score(z,y):
    top=z==z.max(1,keepdims=True)
    idx=np.arange(len(y)),y
    lp=z-np.logaddexp.reduce(z,axis=1)[:,None]
    p=np.exp(lp)
    return np.c_[top[idx]&(top.sum(1)==1),-lp[idx],1+(p*p).sum(1)-2*p[idx],p.max(1),top[idx]/top.sum(1)]

def show(title,a):
    print(title,len(a['sky']),'hits NLL Brier ECE confidence correct>90% accepted')
    for name,r in a.items():
        h,l,b,c,t=r.T
        ece=np.abs(np.bincount(np.minimum(9,(10*c).astype(int)),weights=c-t)).sum()/len(c)
        print(name,int(h.sum()),*np.round([l.mean(),b.mean(),ece,c.mean()],5),int(h[c>.9].sum()),sum(c>.9))

def paired(data,base):
    rng=np.random.default_rng(911)
    samples=np.zeros((20000,4))
    for a,y in data:
        d=(a['full']-a[base])[:,:3]
        groups=np.stack([np.r_[d[y==i].sum(0),(y==i).sum()] for i in np.unique(y)])
        samples+=groups[rng.integers(len(groups),size=(len(samples),len(groups)))].sum(1)
    delta=np.concatenate([a['full']-a[base] for a,y in data])
    print('full vs',base,'wins losses',sum(delta[:,0]>0),sum(delta[:,0]<0),
          '95% station intervals',np.round(np.percentile(samples[:,:3]/samples[:,3:], [2.5,97.5],axis=0),5))

def report(real):
    config=json.loads(Path('fit.json').read_text())
    data=[]
    for m in ([15,16,17] if real else [1,3,5,7]):
        x,y,support=load(m)
        x=np.clip(x/config['scale'],-5,5)
        a={k:score(x[:,:,int(k=='rotated')]@w,y) for k,w in config['weights'].items()}
        data.append((a,y))
        print(m,'true ridge/rim >=10 pixels', (support[np.arange(len(y)),y]>=10).sum(0),
              'all pairs', (support>=10).sum((0,1)),support.shape[:2])
        if real:show(m,a)
    pooled={k:np.concatenate([a[k] for a,y in data]) for k in a}
    show('Apollo' if real else 'simulation',pooled)
    for base in ['sky','rotated']:paired(data,base)
    if not real:
        for i in range(2):show(['clear','occluded'][i],{k:v[i::2] for k,v in pooled.items()})

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:verify()
    report(False)
    if not sys.argv[1:]:report(True)
