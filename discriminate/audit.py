"""Verify transfer of prior results and summarize paired geographic tests."""
from experiment import *
verify()
summary=[]
for ms in [[0,2,4,6],[1,3,5,7],[15,16,17]]:
    km=[];gap=[];eff=[]
    for m in ms:
        U,y,S=load(m)
        i=np.arange(len(y))
        n=hardest(U,y,m)
        assert np.all(y!=n)
        km.extend(distance(m)[y,n])
        gap.extend(U[i,y]-U[i,n])
        a=pooled(S,16)
        assert np.all(a>=pooled(S,0)-1e-10) and np.all(a<=pooled(S,'max')+1e-10)
        s=S[i,y,...,0].reshape(len(y),-1)
        assert s.shape[1]==448
        q=np.exp(logp(16*s))
        eff.extend(1/(q*q).sum(1))
        np.testing.assert_allclose(a[i,y,0],(np.logaddexp.reduce(16*s,axis=1)-np.log(448))/16)
    print(ms,'pair km quartiles',np.percentile(km,[25,50,75]),'baseline beaten',sum(np.array(gap)<0),'median effective samples',np.median(eff))
for tag,ms in [('simulation',[1,3,5,7]),('apollo',[15,16,17])]:
    rows=list(csv.DictReader(open(tag+'.csv')))
    old=list(csv.DictReader(open('../inverse/'+tag+'.csv')))
    def select(k):return [r for r in rows if r['method']==k]
    for name,prior in [('pivot','pivot'),('optimized','joint')]:
        prev=[r for r in old if r['method']==prior]
        now=select(name)
        assert len(now)==len(prev)
        for a,b in zip(now,prev):
            assert all(a[k]==b[k] for k in ['region','group','station','choice'])
            np.testing.assert_allclose(float(a['confidence']),float(b['confidence']),atol=1e-6)
    base=select('pivot')
    keys=sorted(set((r['region'],r['station']) for r in base))
    weight=np.array([[(r['region'],r['station'])==k for r in base] for k in keys],float)
    weight/=weight.sum(1,keepdims=True)
    rng=np.random.default_rng(14513)
    draws=[]
    for m in ms:
        idx=[i for i,k in enumerate(keys) if k[0]==str(m)]
        draws.append(rng.choice(idx,(20000,len(idx))))
    draws=np.concatenate(draws,1)
    for k in dict.fromkeys(r['method'] for r in rows):
        cur=select(k)
        assert [(r['region'],r['group']) for r in cur]==[(r['region'],r['group']) for r in base]
        hit=np.array([int(r['hit']) for r in cur])
        d=hit-np.array([int(r['hit']) for r in base])
        lo,hi=np.percentile((weight@d)[draws].mean(1),[2.5,97.5])
        counts=[sum(int(r['hit']) for r in cur if r['region']==str(m)) for m in ms]
        stats={s:np.mean([float(r[s]) for r in cur]) for s in ['loss','brier','confidence','pair_loss']}
        pair=sum(int(r['pair_hit']) for r in cur)
        summary.append(dict(dataset=tag,method=k,regions=' '.join(map(str,ms)),hits=' '.join(map(str,counts)),
                correct=hit.sum(),n=len(cur),pair_correct=pair,wins=sum(d>0),losses=sum(d<0),
                station_accuracy=(weight@hit).mean(),delta_low=lo,delta_high=hi,**stats))
        if not k.endswith('_positive'):print(tag,k,counts,hit.sum(),pair,np.round(list(stats.values()),5),sum(d>0),sum(d<0))
        if k=='hard':
            assert select('plain') and all(a['choice']==b['choice'] for a,b in zip(cur,select('plain')))
            print('station',(weight@hit).mean(),lo,hi)
            for a,b in zip(base,cur):
                if a['choice']!=b['choice']:print('changed',a['choice'],b)
with open('metrics.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
    w.writeheader();w.writerows(summary)
