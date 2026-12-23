"""Summarize frozen predictions and validate gate independence and reuse of baselines."""
from select_cv import *
verify()
cfg=json.load(open('config.json'))
c=cfg['reliability']
methods=[];quality=[];coverage=[];binning=[]
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
for ms,tag in [(test,'simulation'),([15,16,17],'apollo')]:
    rows=list(csv.DictReader(open(tag+'.csv')))
    def sel(k):return [a for a in rows if a['method']==k]
    ref=sel('baseline')
    old=[r for r in csv.DictReader(open('../crossview/'+tag+'.csv')) if r['poses']=='fits' and r['method']=='base']
    for a,b in zip(ref,old,strict=True):
        assert all(a[k]==b[k] for k in ['region','group','station','choice'])
        np.testing.assert_allclose(float(a['confidence']),float(b['confidence']),atol=1e-7)
    keys=[(int(a['region']),int(a['station'])) for a in ref]
    units=sorted(set(keys))
    weights=np.array([[a==b for b in keys] for a in units],float)
    weights/=weights.sum(1,keepdims=True)
    rng=np.random.default_rng(53170)
    draws=[]
    for m in ms:
        ix=[j for j,u in enumerate(units) if u[0]==m]
        draws.append(rng.choice(ix,(20000,len(ix))))
    draws=np.concatenate(draws,1)
    def interval(x):
        return np.percentile((weights@x)[draws].mean(1),[2.5,97.5])
    for name in dict.fromkeys(r['method'] for r in rows):
        cur=sel(name)
        assert [(int(r['region']),int(r['station'])) for r in cur]==keys
        hit=np.array([int(r['hit']) for r in cur])
        cnt=[sum(int(r['hit']) for r in cur if int(r['region'])==m) for m in ms]
        for comp in ['baseline','all'] if name=='selective' else ['baseline']:
            base=sel(comp)
            d=hit-np.array([int(r['hit']) for r in base])
            lo,hi=interval(d)
            stats={k:np.mean([float(r[k]) for r in cur]) for k in ['loss','brier','confidence']}
            dl=np.array([float(r['loss'])-float(s['loss']) for r,s in zip(cur,base)])
            ll,lh=interval(dl)
            methods.append(dict(dataset=tag,method=name,reference=comp,regions=' '.join(map(str,ms)),counts=' '.join(map(str,cnt)),
                  correct=hit.sum(),n=len(hit),station_accuracy=(weights@hit).mean(),
                  gains=sum(d>0),losses=sum(d<0),low=lo,high=hi,loss_delta_low=ll,loss_delta_high=lh,**stats))
            if '_matched' not in name:print(tag,name,comp,cnt,hit.sum(),sum(d>0),sum(d<0),np.round(list(stats.values()),5))
            if name=='selective' and comp=='baseline':
                for a,b in zip(cur,base):
                    if a['choice']!=b['choice']:print('changed',a['region'],a['group'],a['station'],b['choice'],a['choice'])
    fields=[]
    for m in ms:
        d=load(m)
        p,g,z=inputs(d,c)
        # Replacing all withheld evidence cannot influence the reliability decision.
        fake=dict(d,pred=-d['pred'])
        a,b,_=inputs(fake,c)
        np.testing.assert_array_equal(g,b)
        np.testing.assert_array_equal(p,a)
        np.testing.assert_allclose(z['all'],z['selective']+z['rejected'],atol=1e-10)
        np.testing.assert_allclose(z['abs_gated'],z['abs_fixed']+z['selective'],atol=1e-10)
        y=d['y'];idx=np.arange(len(y)),y
        delta=d['pred'][...,1]-d['pred'][...,0]
        wrong=np.arange(g.shape[1])[None,:]!=y[:,None]
        coverage.append(dict(region=m,queries=len(y),accepted_correct=g[idx].sum(),correct_folds=g[idx].size,
                        accepted_wrong=g[wrong].sum(),wrong_folds=g[wrong].size,
                        any_at_true=g[idx].any(1).sum(),any_at_any=g.any((1,2)).sum(),
                        true_gain=delta[idx].mean(),wrong_gain=delta[wrong].mean()))
        vals=[p[idx],g[idx],delta[idx],d['features'][idx][...,0],d['features'][idx][...,1]]
        if m<12:
            gt=d['gt']
            vals.extend([np.linalg.norm(d['x'][idx]-gt[:,None],axis=-1),
                         np.broadcast_to(np.linalg.norm(gt,axis=1)[:,None],p[idx].shape)])
        fields.append(np.stack(vals))
    a=np.concatenate(fields,1)
    p,g,delta,gap,spread=a[:5]
    g=g.astype(bool)
    if tag=='simulation':
        error,zero=a[5:]
        label=(error<=5)
        brier=(p-label)**2
        baseline=(c['base']-label)**2
        print('Brier/constant/difference CI',brier.mean(),baseline.mean(),interval((brier-baseline).mean(1)))
        for l,h in zip([0,.1,.2,.3,.4,.5],[.1,.2,.3,.4,.5,1.01]):
            s=(p>=l)&(p<h)
            if s.any():binning.append(dict(low=l,high=h,n=s.sum(),pred=p[s].mean(),actual=label[s].mean()))
    for k,q in [('all',np.ones_like(g)),('accepted',g),('rejected',~g)]:
        row=dict(dataset=tag,group=k,n=q.sum(),total=q.size,queries=q.any(1).sum(),mean_probability=p[q].mean(),
                 held_gain=delta[q].mean(),gap=gap[q].mean(),spread=spread[q].mean())
        if tag=='simulation':
            row.update(within5m=label[q].mean(),error=error[q].mean(),center_error=zero[q].mean(),
                       center_within5m=(zero[q]<=5).mean(),brier=brier[q].mean(),constant_brier=baseline[q].mean())
        quality.append(row)
        print(row)
    for label,x in [('gated held gain',g*delta),('all held gain',delta)]:
        print(label,x.mean(),interval(x.mean(1)))
    if tag=='simulation':
        x=np.where(g,error,zero)
        print('gated error, within5, error change CI',x.mean(),(x<=5).mean(),interval((x-zero).mean(1)))
save('metrics',methods);save('reliability',quality);save('coverage',coverage);save('bins',binning)
