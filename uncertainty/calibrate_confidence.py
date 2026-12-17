"""Exploratory temperature scaling. Fit on simulation or the other two missions."""
import numpy as np
from analysis import combine
def sample(tags,y):
    scores=np.concatenate([combine(np.load(t+'.npz')['values'])['full'] for t in tags])
    return scores-scores.max(1,keepdims=True),y

def evaluate(data,beta):
    x,y=data
    lp=x*beta
    lp-=np.logaddexp.reduce(lp,axis=1)[:,None]
    p=np.exp(lp)
    idx=np.arange(len(y))
    true=p[idx,y]
    if beta==0:x=np.zeros_like(x)
    correct=x[idx,y]==0
    tied=(x==0).sum(1)>1
    # Distribute exact ties uniformly for probability metrics only.
    success=correct/(x==0).sum(1)
    assert np.all((~tied)|np.all(x==0,1))
    return np.c_[-lp[idx,y],(p*p).sum(1)-2*true+1,p.max(1),success]

def fit(samples):
    # Convex log loss in inverse temperature, bounded to [0,10].
    lo,hi=0.,10.
    for _ in range(50):
        b=(hi+lo)/2
        grad=0.
        for x,y in samples:
            z=np.exp(x*b)
            grad+=((x*z).sum(1)/z.sum(1)-x[np.arange(len(y)),y]).sum()
        if grad>0:hi=b
        else:lo=b
    return (hi+lo)/2

def report(label,rows):
    loss,brier,conf,ok=rows.T
    error=0.
    for k in range(10):
        u=np.minimum((conf*10).astype(int),9)==k
        error+=abs((conf[u]-ok[u]).sum())/len(rows)
    print(label,'NLL Brier confidence ECE',np.round([loss.mean(),brier.mean(),conf.mean(),error],4),
          'above 0.90',int(ok[conf>.9].sum()),'of',(conf>.9).sum())

regions=['Imbrium','Tranquillitatis','far_n','far_s','north','south']
sim=[sample([j[:-1]+r+j[-1] for r in regions],np.tile(np.repeat(np.arange(12),3),6)) for j in ['0','1','m0','m1']]
real=[]
for m in (15,16,17):
    d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
    real.append(sample([f'apollo{m}'],np.array([list(sites).index(t) for t in d['station']])))
cal=fit(sim)
loo=[fit([d for j,d in enumerate(real) if j!=i]) for i in range(3)]
print('temperatures',1/cal,1/np.array(loo))
report('sim raw',np.concatenate([evaluate(d,1) for d in sim]))
for name,B in [('uniform',[0]*3),('raw',[1]*3),('from simulation',[cal]*3),('other missions',loo)]:
    report(name,np.concatenate([evaluate(d,b) for d,b in zip(real,B)]))
