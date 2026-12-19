"""Verify decisions and evaluate paired changes with station as sampling unit."""
from far import np,csv,axes,M,verify,modes
from blind import corr,prominence
verify()
x=np.random.default_rng(258).normal(size=720)
assert corr(x,np.roll(x,17)).argmax()==17
np.testing.assert_allclose(prominence(-x,4),-prominence(x,4))
training=np.concatenate([axes(i)[:,1] for i in range(0,8,2)])
metrics=[]
for tag,kind in [('simulation','complete'),('apollo','masked')]:
    a=np.load(tag+'.npz')
    key=a['key'];y=a['y']
    n=len(y)
    people=sorted(set(zip(key[:,0],y)))
    units=np.array([((key[:,0]==m)&(y==t)) for m,t in people],float)
    units/=units.sum(1,keepdims=True)
    rng=np.random.default_rng(8157)
    ids=[]
    regions=np.unique(key[:,0])
    for m in regions:
        r=[j for j,u in enumerate(people) if u[0]==m]
        ids.append(rng.choice(r,(20000,len(r))))
        u=axes(m)[:,1]
        dist=3474800*np.arcsin(np.linalg.norm(u[:,None]-training,axis=2)/2)
        knots=M.distances(m)
        print(m,'min separation km',dist.min()/1000,'knots',knots[np.searchsorted(knots,[1000,3000,5000])])
    draws=np.concatenate(ids,axis=1)
    def ci(delta):
        return np.percentile((units@delta)[draws].mean(1),[2.5,97.5])
    def choice(p):
        return np.where((p==p.max(1,keepdims=True)).sum(1)>1,-1,p.argmax(1))
    reference={(int(r['region']),int(r['group'])):r for r in csv.DictReader(open('../geoval/decisions.csv'))
               if r['kind']==kind and r['case']=='pivot'}
    for (m,g),t,q in zip(key,y,a['pivot']):
        r=reference[m,g]
        assert t==int(r['station']) and q.argmax()==int(r['choice'])
        np.testing.assert_allclose(q.max(),float(r['confidence']),atol=1e-7)
    for name in ['pivot',*modes,'shape','blind','blind_all']:
        P=a[name]
        np.testing.assert_allclose(P.sum(1),1)
        z=choice(P);hit=(z==y).astype(float)
        base='blind_all' if name.startswith('blind') else 'pivot'
        delta=hit-(choice(a[base])==y)
        loss=-np.log(P[np.arange(n),y])
        brier=1-2*P[np.arange(n),y]+(P**2).sum(1)
        for m in [*regions,'all']:
            ix=np.ones(n,bool) if m=='all' else key[:,0]==m
            row=dict(tag=tag,method=name,region=m,n=ix.sum(),correct=int(hit[ix].sum()),
                     ties=sum(z[ix]<0),loss=loss[ix].mean(),brier=brier[ix].mean(),
                     confidence=P[ix].max(1).mean(),reference=base,wins=sum(delta[ix]>0),losses=sum(delta[ix]<0),
                     changed=sum(z[ix]!=choice(a[base])[ix]))
            if m=='all':
                lo,hi=ci(delta)
                row.update(station_accuracy=(units@hit).mean(),delta_low=lo,delta_high=hi)
                print(name,row['correct'],row['ties'],round(row['loss'],4),round(row['brier'],4),row['wins'],row['losses'])
            metrics.append(row)
    for ref in ['pivot','all']:
        d=(choice(a['visible'])==y)*1.-(choice(a[ref])==y)
        print('visible vs',ref,'station delta',(units@d).mean(),'interval',ci(d))
    for (m,g),t,b,q in zip(key,y,choice(a['pivot']),choice(a['visible'])):
        if b!=q:print('changed',m,g,'truth',t,'pivot',b,'visible',q)
    for j in [0,1,5,6]:
        mass=a['B'][np.arange(n),j,y,a['U'][np.arange(n),y].argmax(1)]
        print(modes[j],'median support',np.median(mass),'empty',sum(mass==0))
with open('metrics.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=max(metrics,key=len),lineterminator='\n')
    w.writeheader();w.writerows(metrics)
