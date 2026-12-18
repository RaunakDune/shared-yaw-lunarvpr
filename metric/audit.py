"""Replay saved logits and audit scale estimates without changing decisions."""
import runpy,json,numpy as np
api=runpy.run_path('study.py')
verify,methods=api['verify'],api['methods']

def read(name):
    return np.genfromtxt(name+'.csv',delimiter=',',names=True)

def report(tag,a):
    ref=a['reference']
    print(tag,'attempts',len(a))
    if not len(a):return
    for k,gain in [('scale','gain'),('plane','plane_gain')]:
        pred=a[k]
        accepted=(pred>0)&(a[gain]>0)
        print(k,'median, zero, accepted',round(np.median(pred),3),sum(pred==0),sum(accepted))
        if (ref>0).all():
            good=(pred>=ref/2)&(pred<=ref*2)
            print('factor two, accepted good, median absolute error',sum(good),sum(accepted&good),round(np.median(abs(pred-ref)),3))

verify()
cfg=json.load(open('config.json'))
for tag in ['simulation','apollo']:
    d=read(tag)
    pairs=read(tag+'_pairs')
    z=np.load(tag+'.npz')
    for m in np.unique(d['region']).astype(int):
        a=d[d['region']==m]
        for k in methods:
            v=z[k+str(m)]*cfg['beta'][k]
            assert np.isfinite(v).all()
            best=v.max(1)
            assert np.array_equal(np.where((v==best[:,None]).sum(1)==1,v.argmax(1),-1),a[k])
            assert np.allclose(np.exp(best-np.logaddexp.reduce(v,axis=1)),a[k+'_confidence'])
    assert np.all(d['near_n']+d['far_n']+d['outlier_n']==d['tracks'])
    print(tag,'track counts',[sum(d[k]) for k in ['tracks','near_n','far_n','outlier_n']])
    print('changed vs full',[(k,int(sum(d[k]!=d['full']))) for k in methods])
    if tag=='simulation':
        print('confusion',np.array([[int(sum(d[f'c{i}{j}'])) for j in range(3)] for i in range(3)]))
        for k in ['pivot_radius','metric_radius']:
            print(k,'median and mean absolute errors',np.median(abs(d[k]-d['true_radius'])),np.mean(abs(d[k]-d['true_radius'])))
        for k in ['rel0','rel1']:print('conditional relative errors',k,np.nanmedian(d[k]),sum(np.isfinite(d[k])))
        for span in [0,3,200,1200]:report(span,pairs[pairs['reference']==span])
    else:
        prior=read('../multibase/apollo')
        for k in ['region','station','group','pivot','zero']:assert np.array_equal(prior[k],d[k])
        print('Apollo radius medians, zero and at bound',np.median(d['pivot_radius']),np.median(d['metric_radius']),
              sum(d['metric_radius']==0),sum(d['metric_radius']==.9))
        for row in d[d['pivot']!=d['full']]:
            print('change',[int(row[k]) for k in ('region','group','station','pivot','full','static','wrong')])
        # The previous table grouped directions by source, preserving order within source.
        pairs=pairs[np.argsort(pairs['region']*100+pairs['group'],kind='stable')]
        old=read('../multibase/apollo_pairs')
        for k in ['region','group','camera','matches','partner']:
            assert np.array_equal(pairs[k],old[k if k!='partner' else 'partner_or_sim_metres'])
        distinct=np.isfinite(pairs['reference'])
        report('same station (unknown scale)',pairs[~distinct])
        report('different stations',pairs[distinct])
        report('previous mismatches',pairs[distinct&(old['accepted_inliers']>0)])
        for m in (15,16,17):report(m,pairs[distinct&(pairs['region']==m)])

# Exploratory negative control. Preserve each mission's empirical scale distribution.
pairs=read('apollo_pairs')
maps=np.load('ridgebank.npz')
rng=np.random.default_rng(215)
totals=np.zeros(5000)
for m in [15,16,17]:
    a=pairs[(pairs['region']==m)&np.isfinite(pairs['reference'])]
    assert np.array_equal(a['group'][::2],a['partner'][1::2])
    r=a['reference'];s=a['scale']
    good=lambda x:(x>=r*.5)&(x<=2*r)
    order=rng.random((len(totals),len(s)//2)).argsort(1)
    n=good(s.reshape(-1,2)[order].reshape(len(totals),-1)).sum(1)
    totals+=n
    print(m,'shuffled mean',n.mean(),'estimate within factor two in both directions',
          sum(good(s).reshape(-1,2).all(1)),'/',len(s)//2)
    lat,lon=np.deg2rad(maps['ll'+str(m)]).T
    xyz=1737400*np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
    for k in ['pivot','full']:
        ids=d[k][d['region']==m].astype(int)
        assert min(ids)>=0
        loc=xyz[ids]
        estimate=np.linalg.norm(loc[a['group'].astype(int)]-loc[a['partner'].astype(int)],axis=1)
        print(m,k,'lookup factor-two hits and MAE',sum(good(estimate)),np.mean(abs(estimate-r)))
print('shuffled mean and 95 percent range',totals.mean(),np.percentile(totals,[2.5,97.5]))
