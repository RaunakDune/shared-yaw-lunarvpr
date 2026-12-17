"""Post-freeze reliability diagnostic, fixed coverage and station summaries."""
from report import *
import csv
verify()
temps=json.loads(Path('temperature.json').read_text())
counts=[]
boot=np.zeros((20000,2))
rng=np.random.default_rng(24122026)
slices=[]
for m in (15,16,17):
    tag='scores_photo'+str(m)
    src=np.load(tag+'.npz')
    assert str(src['sha']) in Path('maps.sha256').read_text()
    x=load(tag)
    d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
    y=np.array([list(sites).index(t) for t in d['station']])
    first=src['stats'][:,:,1].mean(1)
    print(m,'250 m switches by station',np.round(first,3))
    z=[per(x[:,:,2],y,t[2]) for t in temps.values()]
    v=np.c_[np.ones(len(y)),z[0][:,1]-z[1][:,1]]
    groups=np.stack([v[y==i].sum(0) for i in range(len(sites))])
    boot+=groups[rng.integers(len(sites),size=(len(boot),len(sites)))].sum(1)
    print(m,'NLL broad, short, alternate',np.round([a[:,1].mean() for a in z],4))
    print(m,'draw halves correct',[int((pred(x[:,:,k])==y).sum()) for k in (3,4)])
    a=np.stack([per(x[:,:,i],y,t) for i,t in enumerate(temps['broad'])])
    print(m,'direct minus nominal by station',[int(delta) for delta in np.bincount(y,weights=a[2,:,0]-a[0,:,0])])
    slices.append(a)
    for i,name in enumerate(models):
        for pct in [5,10,25,50,75,100]:
            n=round(len(y)*pct/100)
            score=a[i,:,3]
            cut=np.sort(score)[-n]
            high=score>cut
            hits=a[i,high,0].sum()+(n-high.sum())*a[i,score==cut,0].mean()
            counts.append([m,name,pct,n,hits])
print('broad minus short NLL interval',np.percentile(boot[:,1]/boot[:,0],[2.5,97.5]))
with open('coverage.csv','w',newline='') as f:
    csv.writer(f,lineterminator=chr(10)).writerows([['mission','model','percent','count','correct']]+counts)
for pct in [5,10,25,50,75,100]:
    print(pct,[np.sum([r[3:] for r in counts if r[1]==model and r[2]==pct],axis=0).tolist() for model in models])
for name,a in zip(models,np.concatenate(slices,axis=1)):
    ok,_,_,confidence,_=a.T
    print(name,'above 99%',int(ok[confidence>.99].sum()),'of',int(sum(confidence>.99)))

# Post-run diagnostic using the same simulation-fitted temperature in every arm.
for t in [temps['broad'][0],temps['broad'][2],5.911800506329418]:
    pooled=[]
    for m in (15,16,17):
        d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
        y=np.array([list(sites).index(v) for v in d['station']])
        x=load('scores_photo'+str(m))
        pooled.append(np.stack([per(x[:,:,k],y,t) for k in range(3)]))
    show('same T '+str(t),np.concatenate(pooled,axis=1))
