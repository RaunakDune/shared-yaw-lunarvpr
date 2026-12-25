"""Follow-up diagnostics. No refitting or model selection."""
from study import *

def run_checks():
    verify()
    cfg=json.load(open('config.json'))
    z=np.load('scores.npz')
    rows=[];changes=[]
    for m in test+missions:
        d,g,y,sky,sun,A=prepare(m,cfg['weights'])
        idx=np.arange(len(y))
        if m in test:
            sol=np.rint(sun[:,0]/30).astype(int)%12+12*(sun[:,1]==28)
            for k in ['local','full','cast','radiance','signed','unsigned','shift','reverse']:
                h=pool(A[k],g)[idx,:,sol]
                for kind,base,weight in [('solo',0,'solo'),('fused',sky*cfg['sky'],'fused')]:
                    scores=base+h*cfg[k][weight]
                    lp=logp(scores)
                    for i,t in enumerate(y):
                        rows.append(dict(region=m,group=i,method=k,mode=kind,elevation=sun[i,1],
                            hit=int((scores[i]>=scores[i,t]).sum()==1),bits=-lp[i,t]/np.log(2)))
        for k,b in [('full','sky'),('full','local'),('full','shift_common'),('full','reverse_common')]+(
                [('bundle_full','bundle')] if m in missions else []):
            a=z[f'{m}_{k}'];r=z[f'{m}_{b}']
            for i,t in enumerate(y):
                changes.append(dict(region=m,group=i,method=k,reference=b,station=t,
                   prediction=a[i].argmax(),old=r[i].argmax(),
                   bits_delta=(logp(r)[i,t]-logp(a)[i,t])/np.log(2)))
    save('known_sun',rows)
    save('differences',changes)
    # Secondary contrasts, added after inspecting the frozen primary results.
    rng=np.random.default_rng(741)
    intervals=[]
    for a,b in [('signed','unsigned'),('signed','sky'),('independent','sky'),('signed_only','unsigned_only')]:
        samples=np.zeros((20000,3))
        wins=losses=0
        for m in missions:
            y=np.load(f'../inverse/prior{m}.npz')['y']
            i=np.arange(len(y))
            x,v=[logp(z[f'{m}_{k}']) for k in (a,b)]
            def success(q):return (q>=q[i,y,None]).sum(1)==1
            delta=success(x).astype(int)-success(v)
            wins+=int((delta>0).sum())
            losses+=int((delta<0).sum())
            obs=np.c_[delta,(v[i,y]-x[i,y])/np.log(2),np.ones(len(i))]
            units=np.stack([obs[y==j].sum(0) for j in np.unique(y)])
            samples+=units[rng.integers(len(units),size=(len(samples),len(units)))].sum(1)
        lo,hi=np.percentile(samples[:,:2]/samples[:,2:],[2.5,97.5],axis=0)
        intervals.append(dict(method=a,reference=b,wins=wins,losses=losses,
            lo=lo[0],hi=hi[0],bits_lo=lo[1],bits_hi=hi[1]))
    save('secondary',intervals)
    for k in dict.fromkeys(r['method'] for r in rows):
        print(k,[sum(r['hit'] for r in rows if r['method']==k and r['mode']==mode)
                 for mode in ['solo','fused']])
if __name__=='__main__':run_checks()
