"""Post-run reliability and position diagnostics. No model updates."""
import numpy as np
from analysis import combine,decision
from itertools import product
allrows=[]
for m in [15,16,17]:
    if m==15:
        d=np.load('../TerrainPose/labels.npz')
        sites=np.load('../TerrainPose/maps.npz')['station']
        base=np.load('../TerrainPose/rankings.npz')['merged']
        vis=np.load('../TerrainPose/observations.npz')['edge'][:,:,1].mean(1)
    else:
        d=np.load(f'../apollo{m}/validation.npz')
        sites=d['sites']
        base=d['nominal'].copy()
        vis=d['nominal_vis'].copy()
        base[d['has']]=d['film']
        vis[d['has']]=d['film_vis']
    truth=np.array([list(sites).index(t) for t in d['station']])
    archive=np.load(f'apollo{m}.npz')
    a=combine(archive['values'])
    s=a['full']
    lp=s-np.logaddexp.reduce(s,axis=1)[:,None]
    c=np.exp(lp.max(1))
    hit=decision(s)==truth
    old=(decision(base)==truth)&(vis>=.1)
    rows=np.c_[c,hit,old,-lp[np.arange(len(truth)),truth],decision(s)==decision(combine(archive['coarse'])['full'])]
    allrows.append(rows)
    print('Mission',m,'decisions changed by offset mixture',(decision(s)!=decision(a['scale'])).sum())
    print('station hit deltas',np.bincount(truth,weights=hit.astype(int)-old))
rows=np.concatenate(allrows)
print('pooled confidence, accuracy, old accuracy, NLL, agreement',rows.mean(0))
for lo,hi in [(0,.5),(.5,.9),(.9,.99),(.99,1.00001)]:
    g=rows[(rows[:,0]>=lo)&(rows[:,0]<hi)]
    if len(g):print(lo,hi,len(g),g[:,0].mean(),g[:,1:3].sum(0))
