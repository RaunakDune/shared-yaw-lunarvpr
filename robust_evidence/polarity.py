"""Post-freeze signed relief diagnostic. No changes to the classifier."""
from audit import *
def polarity():
    cfg=json.load(open('config.json'))
    rows=[]
    for m in test+real:
        for e in entries(m):
            if e['domain']!='original':continue
            for k in ['fixed','clean']:
                _,tau,gain,p=cfg['models'][k]
                y,A,_=transform(e,tau)
                D=gain*e['H'][::5]@A.T
                pos=logpdf(y-D,p)-logpdf(y,p)
                neg=logpdf(y+D,p)-logpdf(y,p)
                ids=np.flatnonzero(np.r_[True,np.diff(e['track'])!=0])
                def limit(x):return np.add.reduceat(x,ids,axis=1).clip(-1,1)
                for model in ([k,'bounded'] if k=='fixed' else [k]):
                    a,b=(limit(pos),limit(neg)) if model=='bounded' else (pos,neg)
                    t=cfg['settings'][model]['best'][1]/e['n']
                    for arm,L in [('actual',a),('inverted',b),('odd',(a-b)/2),('even',(a+b)/2)]:
                        z=t*L.sum(1)
                        q=logp(z)
                        rows.append(dict(region=m,group=e['j'],truth=e['truth'],model=model,arm=arm,
                                  gain=np.log2(len(q))+q[e['truth']]/np.log(2),hit=int(z.argmax()==e['truth'])))
    save('polarity',rows)
    prior={(r['region'],r['group'],r['method']):float(r['gain']) for r in read('predictions') if r['domain']=='original'}
    rng=np.random.default_rng(2722)
    results=[]
    for k in ['fixed','bounded','clean']:
        for arm in ['actual','inverted','odd','even','difference']:
            total=np.zeros((20000,2));allvals=[]
            for m in real:
                def select(a):return [r for r in rows if r['region']==m and r['model']==k and r['arm']==a]
                a=select(arm if arm!='difference' else 'actual')
                vals=np.array([r['gain'] for r in a])
                if arm=='actual':
                    np.testing.assert_allclose(vals,[prior[str(m),str(r['group']),k+'_robust'] for r in a],atol=1e-8)
                if arm=='difference':vals-=np.array([r['gain'] for r in select('inverted')])
                allvals.extend(vals)
                ids=np.array([r['truth'] for r in a])
                u=np.stack([[vals[ids==s].sum(),sum(ids==s)] for s in np.unique(ids)])
                total+=u[rng.integers(len(u),size=(len(total),len(u)))].sum(1)
            lo,hi=np.percentile(total[:,0]/total[:,1],[2.5,97.5])
            print(k,arm,round(np.mean(allvals),4),round(lo,4),round(hi,4))
            results.append(dict(model=k,arm=arm,gain=np.mean(allvals),lo=lo,hi=hi))
    save('polarity_summary',results)
if __name__=='__main__':polarity()
