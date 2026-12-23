"""Query-balanced scores, descriptive within-region station intervals and invariants."""
from counter import *
verify()
cfg=json.load(open('config.json'))
station=[];binary=[];changes=[];summary=[]
for tag,ms in [('simulation',test),('apollo',[15,16,17])]:
    rows=list(csv.DictReader(open(tag+'.csv')))
    def by(k):return [a for a in rows if a['method']==k]
    prev=list(csv.DictReader(open('../threeway/'+tag+'.csv')))
    for k,prior in [('baseline','baseline'),('raw','all')]:
        for a,b in zip(by(k),[r for r in prev if r['method']==prior],strict=True):
            assert all(a[t]==b[t] for t in ('region','group','station','choice'))
            np.testing.assert_allclose(float(a['confidence']),float(b['confidence']),atol=1e-8)
    base=by('baseline')
    keys=[(int(a['region']),int(a['group'])) for a in base]
    units=[(int(a['region']),int(a['station'])) for a in base]
    sites=sorted(set(units))
    W=np.array([[u==v for u in units] for v in sites],float)
    W/=W.sum(1,keepdims=True)
    rng=np.random.default_rng(63927)
    draws=[]
    for m in ms:
        j=[i for i,k in enumerate(sites) if k[0]==m]
        draws.append(rng.choice(j,(20000,len(j))))
        d=prepare(m)
        before=d['X']
        d['B'][:]=0
        np.testing.assert_array_equal(before,fitting_features(d['state'],d['A'],d['D']))
        order=np.arange(len(d['D']))[::-1]
        swapped=fitting_features(d['state'][:,order],d['A'][:,order],d['D'][order][:,order])
        np.testing.assert_allclose(swapped,before[:,order][:,:,order])
        np.testing.assert_allclose(before[...,:15],before.swapaxes(1,2)[...,:15])
        np.testing.assert_allclose(before[...,15:],-before.swapaxes(1,2)[...,15:])
    draws=np.concatenate(draws,1)
    def interval(x):
        a=W@x
        return [a.mean(),*np.percentile(a[draws].mean(1),[2.5,97.5])]
    for k in dict.fromkeys(a['method'] for a in rows):
        r=by(k)
        assert [(int(a['region']),int(a['group'])) for a in r]==keys
        hit=np.array([int(a['hit']) for a in r])
        delta=hit-np.array([int(a['hit']) for a in base])
        losses=np.array([float(a['loss'])-float(b['loss']) for a,b in zip(r,base)])
        point,low,high=interval(delta)
        dl,ll,lh=interval(losses)
        counts=[sum(int(a['hit']) for a in r if int(a['region'])==m) for m in ms]
        stats={s:np.mean([float(a[s]) for a in r]) for s in ['loss','brier','confidence']}
        diff=[(a,b) for a,b in zip(base,r) if a['choice']!=b['choice']]
        for a,b in diff:
            changes.append(dict(tag=tag,method=k,region=a['region'],group=a['group'],truth=a['station'],
                           original=a['choice'],new=b['choice']))
        station.append(dict(tag=tag,method=k,regions=' '.join(map(str,ms)),hits=' '.join(map(str,counts)),
            n=len(r),correct=sum(hit),changed=len(diff),wins=sum(delta>0),losses=sum(delta<0),
            station_accuracy=(W@hit).mean(),delta=point,low=low,high=high,loss_delta=dl,loss_low=ll,loss_high=lh,**stats))
        print(tag,k,counts,len(diff),sum(delta>0),sum(delta<0),np.round(list(stats.values()),5))
    pairs=list(csv.DictReader(open(tag+'_pairs.csv')))
    for group in ['strongest','near','all']:
        a=[r for r in pairs if group=='all' or r[group]=='1']
        y=np.array([int(r['sign']) for r in a])
        ix=np.array([keys.index((int(r['region']),int(r['group']))) for r in a])
        def avg(x):
            count=np.bincount(ix,weights=(y!=0))
            assert np.all(count>0)
            return np.bincount(ix,weights=x*(y!=0))/count
        target=(y==1).astype(float)
        g=np.array([float(r['gain']) for r in a])
        l=np.array([float(r['llr']) for r in a])
        p=np.array([float(r['full']) for r in a])
        q=np.array([float(r['other']) for r in a])
        check=np.where(y>0,np.log(p)-np.log1p(-q),np.log1p(-p)-np.log(q))
        np.testing.assert_allclose(l,np.where(y==0,0,check),atol=1e-8)
        summary.append(dict(dataset=tag,group=group,n=len(y),ties=sum(y==0),positive=avg(target).mean(),
                       delta_gain=avg(g).mean(),mean_log_ratio=avg(l).mean(),
                       implied_probability=avg(1/(1+np.exp(-l))).mean(),
                       pair_identity_loss=avg(np.logaddexp(0,-l)).mean(),
                       pair_identity_win=avg((l>0).astype(float)).mean()))
        losses={}
        for k in ['constant','blind','symmetric','full']:
            p=np.array([float(r[k]) for r in a])
            loss=avg(-target*np.log(p)-(1-target)*np.log1p(-p))
            losses[k]=loss
            delta,lo,hi=interval(loss-losses['constant'])
            brier=avg((target-p)**2)
            binary.append(dict(dataset=tag,group=group,model=k,logloss=loss.mean(),brier=brier.mean(),
                               forecast=avg(p).mean(),correct=avg((p>.5)==target).mean(),station_delta=delta,low=lo,high=hi))
        if group=='strongest':
            print('full vs constant',interval(losses['full']-losses['constant']),'vs blind',interval(losses['full']-losses['blind']))
save('station_metrics',station);save('forecast_metrics',binary)
save('changes',changes);save('pair_metrics',summary)
