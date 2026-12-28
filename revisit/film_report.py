"""Results on Apollo film.   python film_report.py PARTS      reads data/film_both*.npz, writes film.csv
Six: mean over 200 random choices of six photographs of whether the right station has the highest score, the same choices for all methods. All: every photograph. Intervals: 20,000 resamples of the stations with their sets. The output factors do not change the order of the places for terrain, images and joint. For separate they set the balance, and the factor of terrain falls with the square root of the number of photographs."""
import sys,json,csv,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PARTS=int(sys.argv[1]);sys.argv=[sys.argv[0],'x'];C=json.loads((HERE/'config.json').read_text())['output'];J={s['set']:s for s in json.loads((Path(os.environ['NEWFILM'])/'sets.json').read_text())['sets']};HGC=json.loads((Path(os.environ['HG'])/'config.json').read_text());lse=lambda a,ax:(lambda m:np.squeeze(m,ax)+np.log(np.exp(a-m).sum(ax)))(a.max(ax,keepdims=True))
B=np.arange(0,HGC['bend']['most']+.1,3.);w=np.exp(-B/HGC['bend']['decay']);w[0]=0;w=w/w.sum()*HGC['bend']['flat'];w[0]=1-HGC['bend']['flat'];zs=np.array(HGC['grid']['zs']);zw=-.5*zs**2;zw=zw-lse(zw,0)
def total(T):a=lse(T.astype(float)+zw[None,None,:,None,None],2).sum(0)+np.log(w)[None,:,None]-np.log(T.shape[1]);return lse(a.reshape(-1,a.shape[-1]),0)
def scores(D,k,i,n):
    """Scores of all stations from the photographs i. n: 'six' or 'all', the tables made for that number."""
    T=total(D[f'{k}_terrain'][i]);R=D[f"{k}_ratio{'' if n=='six' else '_all'}"][i].astype(float).sum(0);return dict(terrain=T,images=R,separate=C['separate single']['T']*(6/len(i))**.5*T+C['separate single']['I']*R,joint=total(D[f'{k}_{n}'][i]))
best=lambda s,t:float(s.argmax()==t and (s==s.max()).sum()==1);rows=[];MS=('terrain','images','separate','joint')
for p in range(PARTS):
    D=np.load(HERE/f'data/film_both{p}.npz')
    for k in sorted({int(f.split('_')[0]) for f in D.files}):
        t=int(D[f'{k}_true']);n=len(D[f'{k}_frames']);s=J[k]
        if n<3:continue
        rng=np.random.default_rng([884000,k]);pick=[np.arange(n)] if n<=6 else [np.sort(rng.choice(n,6,replace=False)) for _ in range(200)];q=[scores(D,k,i,'six') for i in pick];a=scores(D,k,np.arange(n),'all');rows.append(dict(set=k,mission=s['mission'],station=s['station'],eva=s['eva'],photographs=n,places=len(D[f'{k}_places']),panoramas=int(D[f'{k}_old'][t]),**{f'six_{m}':round(np.mean([best(x[m],t) for x in q]),4) for m in MS},**{f'all_{m}':int(best(a[m],t)) for m in MS}))
rows.sort(key=lambda r:r['set'])
with open(HERE/'film.csv','w',newline='') as f:o=csv.DictWriter(f,rows[0]);o.writeheader();o.writerows(rows)
a={k:np.array([r[k] for r in rows]) for k in rows[0]};c=np.array([f'{m} {s}' for m,s in zip(a['mission'],a['station'])])
def ci(x,c):u=np.unique(c);s=np.array([x[c==z].sum() for z in u]);m=np.array([(c==z).sum() for z in u]);i=np.random.default_rng(885000).integers(0,len(u),(20000,len(u)));return np.percentile(s[i].sum(1)/m[i].sum(1),[2.5,97.5])
for name,k in (('all sets',a['photographs']>=3),('station has a panorama',a['panoramas']>0),('station has none',a['panoramas']==0)):
    if not k.any():continue
    print(f"\n{name}: {k.sum()} sets at {len(np.unique(c[k]))} stations, chance {np.mean(1/a['places'][k]):.3f}")
    for q in ('six','all'):
        print('  ',q,' '.join('%s %.3f [%.3f, %.3f]'%(m,a[f'{q}_{m}'][k].mean(),*ci(a[f'{q}_{m}'][k].astype(float),c[k]))+(' (%d)'%a[f'{q}_{m}'][k].sum() if q=='all' else '') for m in MS));[print(f'      {x} less',' '.join('%s %+.3f [%+.3f, %+.3f]'%(m,(a[f'{q}_{x}']-a[f'{q}_{m}'])[k].mean(),*ci((a[f'{q}_{x}']-a[f'{q}_{m}'])[k].astype(float),c[k])) for m in MS if m!=x)) for x in ('separate','joint')]
