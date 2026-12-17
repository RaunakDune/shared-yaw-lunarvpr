"""Exploratory stratified station bootstrap after the frozen run."""
import numpy as np
from metrics import load,per,pred,json,Path
temperatures=json.loads(Path('temperature.json').read_text())
rng=np.random.default_rng(18122027)
B=20000
totals=np.zeros((B,7))
combined=[]
for m in [15,16,17]:
    x=load('apollo'+str(m))
    if m==15:
        sites=np.load('../TerrainPose/maps.npz')['station']
        d=np.load('../TerrainPose/labels.npz')
        base=np.load('../TerrainPose/rankings.npz')['merged']
        vis=np.load('../TerrainPose/observations.npz')['edge'][:,:,1].mean(1)
    else:
        d=np.load(f'../apollo{m}/validation.npz')
        sites=d['sites']
        base=d['nominal'].copy()
        vis=d['nominal_vis'].copy()
        base[d['has']]=d['film']
        vis[d['has']]=d['film_vis']
    y=np.array([list(sites).index(t) for t in d['station']])
    ref=((pred(base)==y)&(vis>=.1)).astype(float)
    a,b,c=[per(x[:,:,i],y,temperatures[i]) for i in (0,2,3)]
    combined.append(np.c_[a[:,0],b[:,0],c[:,0],ref])
    v=np.c_[np.ones(len(y)),b[:,0]-a[:,0],b[:,1]-a[:,1],c[:,0]-a[:,0],c[:,1]-a[:,1],b[:,0]-ref,c[:,0]-ref]
    stats=np.array([v[y==j].sum(0) for j in range(len(sites))])
    totals+=stats[rng.integers(len(sites),size=(B,len(sites)))].sum(1)
    print(m,'visibility minus independent station hits',stats[:,1])
    print('visibility station wins ties losses',sum(stats[:,1]>0),sum(stats[:,1]==0),sum(stats[:,1]<0))
    print('visibility integration agreement',sum(pred(x[:,:,2])==pred(load('apollo'+str(m),'coarse')[:,:,2])))
pooled=np.concatenate(combined)
for cand,base in [(1,0),(2,0),(1,3),(2,3)]:
    d=pooled[:,cand]-pooled[:,base]
    print(cand,base,'gains and losses',sum(d>0),sum(d<0))
print('95% percentile intervals for visibility hit and NLL deltas, joint hit and NLL deltas, both hit deltas vs previous solver')
print(np.percentile(totals[:,1:]/totals[:,0:1],[2.5,97.5],axis=0))

from metrics import summary
print('At the independent model temperature, joint and visibility')
for k in (3,2):
    rows=[]
    for m in [15,16,17]:
        d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
        y=np.array([list(sites).index(t) for t in d['station']])
        rows.append(per(load('apollo'+str(m))[:,:,k],y,temperatures[0]))
    print(k,summary(np.concatenate(rows)))
