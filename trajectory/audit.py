"""Paired station resampling and checks of the locked test."""
from evaluate import *
from pack import inputs,pack,chain,c
def audit():
    cfg=check()
    rng=np.random.default_rng(65777)
    effects=[];summary=[]
    for ms in [range(7,11),range(15,18)]:
        south=ms.start==7
        area='south' if south else 'Apollo'
        modes=['single','dense']+(['perfect','fusion4'] if south else [])
        for m in ms:
            h,rr=inputs(m)
            for r in rr:
                assert np.all(np.isfinite(r['edge']))
                if south:
                    assert 0<r['sun']<1
                    T=chain(r,'perfect',0,0)[0]
                    np.testing.assert_allclose(T,r['C'][0].T@r['C'][r['keys']],atol=1e-9)
                else:
                    assert r['C'] is None and r['G'] is None
            for mode in modes:
                path=Path(f'meta{m}{mode}.json')
                raw=path.read_text();before=json.loads(raw)
                pack(m,mode)
                for x,y in zip(before,json.loads(path.read_text()),strict=True):
                    np.testing.assert_allclose(x.pop('old'),y.pop('old'),atol=1e-7)
                    assert x==y
                path.write_text(raw)
        data=list(rows(ms,cfg))
        def arm(k):return [x for x in data if x['method']==k]
        for k in sorted(set(x['method'] for x in data)):
            a=arm(k)
            for name,group in [(area,a)]+[(str(m),[x for x in a if x['block']==m]) for m in ms]+(
                [(str(s),[x for x in a if np.isclose(x['sun'],s)]) for s in [.15,.45,.85]] if south else []):
                summary.append(dict(area=name,method=k,n=len(group),correct=sum(x['hit'] for x in group),
                    ties=sum(x['pred']==-1 for x in group),**{j:np.mean([x[j] for x in group]) for j in ['bits','brier','confidence']}))
        for mode in modes[1:]:
            name='joint_'+mode
            for ref in ['old_'+mode,'old_single','joint_single']+(['joint_perfect'] if south and mode=='fusion4' else []):
                x,y=arm(name),arm(ref)
                assert [(z['block'],z['group']) for z in x]==[(z['block'],z['group']) for z in y]
                for j in ['hit','bits','brier']:
                    delta=np.array([a[j]-b[j] for a,b in zip(x,y)])
                    boot=np.zeros((20000,2))
                    for m in ms:
                        ids=np.array([a['station'] if a['block']==m else -1 for a in x])
                        v=np.array([[delta[ids==i].sum(),(ids==i).sum()] for i in np.unique(ids[ids>=0])])
                        boot+=v[rng.integers(len(v),size=(len(boot),len(v)))].sum(1)
                    lo,hi=np.percentile(boot[:,0]/boot[:,1],[2.5,97.5])
                    effects.append(dict(area=area,method=name,ref=ref,metric=j,delta=delta.mean(),lo=lo,hi=hi))
    save('summary',summary);save('paired',effects)
if __name__=='__main__':audit()
