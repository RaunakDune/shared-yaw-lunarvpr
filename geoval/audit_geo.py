"""Audit folds, match decisions and average over choices before counting stations."""
from collections import defaultdict, Counter
import gzip
from validation_geo import csv, np, axes, distance, Path, verify

def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)

def interval(keys,delta):
    rng=np.random.default_rng(40821)
    stats=np.zeros(20000)
    for m in sorted(set(k[0] for k in keys)):
        a=delta[[i for i,k in enumerate(keys) if k[0]==m]]
        stats+=rng.choice(a,(len(stats),len(a))).sum(1)
    return np.percentile(stats/len(keys),[2.5,97.5])

verify()
assert Path('config.json').read_bytes()==Path('../geograph/config.json').read_bytes()
summary=[];decisions=[];ranges=[]
for kind in ['complete','split','original','masked']:
    with gzip.open(kind+'.csv.gz','rt') as f:rows=list(csv.DictReader(f))
    def key(r):return int(r['region']),int(r['group'])
    truth={key(r):int(r['station']) for r in rows if r['case']=='pivot'}
    reference={key(r):r for r in csv.DictReader(open('../geograph/apollo.csv'))}
    regions=sorted(set(m for m,i in truth))
    d={m:distance(axes(m)[:,1],axes(m)[:,1]) for m in regions}
    cal=np.concatenate([axes(j)[:,1] for j in range(0,8,2)])
    print(kind,'min separation m',min(distance(axes(m)[:,1],cal).min() for m in regions),
          'max residual',max(float(r['residual']) for r in rows))
    cases=defaultdict(lambda:defaultdict(list))
    configs=defaultdict(dict)
    for r in rows:
        m,i=k=key(r);t=truth[k];c=r['case']
        ids=tuple(map(int,r['keep'].split('.')))
        assert i in ids and len(set(ids))==len(ids)
        sites=[truth[m,j] for j in ids]
        assert t==int(r['station']) and int(r['hit'])==(int(r['choice'])==t)
        if kind=='original' and c in ('full','pivot'):
            assert int(r['choice'])==int(reference[k][c])
            np.testing.assert_allclose(float(r['confidence']),float(reference[k][c+'_confidence']),atol=1e-7)
        if c.startswith('exclude'):
            radius=int(c[7:])
            assert ids==tuple(j for a,j in truth if a==m and (j==i or d[m][truth[m,j],t]>radius))
        if c=='random':
            assert len(ids)==sum(a==m and (j==i or d[m][s,t]>1000) for (a,j),s in truth.items())
        if c=='unique':
            assert sorted(sites)==list(range(len(d[m])))
            configs[m].setdefault(ids,[]).append(int(r['hit']))
        if c=='spaced':
            assert all(i==j or d[m][t,truth[m,j]]>1000 for j in ids)
        if c in ('pivot','full') or c.startswith('exclude'):decisions.append(r)
        cases[c][k].append([float(r[s]) for s in ('hit','loss','brier','confidence')]+[int(r['degree'])==0,len(ids)])
    for m,options in configs.items():
        counts=Counter(t for (a,i),t in truth.items() if a==m)
        assert len(options)==np.prod(list(counts.values()))
        assert all(len(v)==len(counts) for v in options.values())
        hits=list(map(sum,options.values()))
        ranges.append(dict(kind=kind,mission=m,stations=len(counts),selections=len(options),
                           minimum=min(hits),mean=np.mean(hits),maximum=max(hits)))
    keys=list(truth)
    def by_query(c):
        assert cases[c].keys()==truth.keys()
        return np.stack([np.mean(cases[c][k],0) for k in keys])
    for c in cases:
        a=by_query(c)
        change=a[:,0]-by_query('full')[:,0]
        pivot=a[:,0]-by_query('pivot')[:,0]
        assert np.isfinite(a).all()
        for region in regions+['all','station']:
            idx=[i for i,(m,j) in enumerate(keys) if region in ('all','station',m)]
            sel=np.eye(len(keys))[idx]
            if region=='station':
                stations=sorted(set((m,t) for (m,_),t in truth.items()))
                sel=np.array([[(m,truth[m,j])==k for m,j in keys] for k in stations],float)
                sel/=sel.sum(1,keepdims=True)
            hit,loss,brier,conf,iso,size=(sel@a).mean(0)
            lo,hi=interval(stations,sel@change) if region=='station' else ('','')
            row=dict(kind=kind,case=c,region=region,n=len(sel),accuracy=hit,loss=loss,brier=brier,
                     confidence=conf,isolated=iso,mean_nodes=size,
                     gains_full=sum(sel@change.clip(0)),losses_full=sum(sel@(-change).clip(0)),
                     gains_pivot=sum(sel@pivot.clip(0)),losses_pivot=sum(sel@(-pivot).clip(0)),
                     delta_full_low=lo,delta_full_high=hi)
            summary.append({k:round(float(v),8) if isinstance(v,np.floating) else v for k,v in row.items()})
            if region=='all':
                print(c,round(hit*len(sel),3),round(loss,4),round(iso,3))
save('metrics',summary);save('decisions',decisions);save('selection',ranges)
