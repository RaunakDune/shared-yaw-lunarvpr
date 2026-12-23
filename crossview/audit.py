"""Clustered comparisons. All averages reduce the four predictions per panorama first."""
from score_cv import *
verify()
metrics=[];physics=[];offsets=[]
def save(f,rows):
    with open(f+'.csv','w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def analyze(ms,tag):
    keys=[];col={}
    def add(name,v):col.setdefault(name,[]).append(v)
    for m in ms:
        for kind in ['fits','cond']:
            U,y,A,B,X=load(m,kind)
            i=np.arange(len(y))
            if kind=='fits':keys.extend([(m,t) for t in y])
            truth=X[i,y]
            if m<12:
                sim=np.load(f'../neighborhoods/block{m}.npz')
                gt=sim['pos']-sim['xy'][y]
            for k,est in enumerate(['center','grid','continuous']):
                q=truth[:,:,k]
                err=np.linalg.norm(q-gt[:,None],axis=2) if m<12 else None
                gap=np.linalg.norm(q[:,::2]-q[:,1::2],axis=2)
                avg=B[:,:,:,k].mean(2)
                competitor=np.where(np.eye(U.shape[1])[y]>0,-np.inf,avg).max(1)
                for field,v in [('fit',A[i,y,:,k].mean(1)),('held',avg[i,y]),('rival',competitor),
                                ('margin',avg[i,y]-competitor),('alternating',B[i,y,:2,k].mean(1)),
                                ('halves',B[i,y,2:,k].mean(1)),('disagreement_m',gap.mean(1)),
                                ('offset_m',np.linalg.norm(q,axis=2).mean(1))]:
                    add((kind,est,field),v)
                if err is not None:
                    add((kind,est,'error_m'),err.mean(1))
                    add((kind,est,'within5m'),(err<=5).mean(1))
                for j in i:
                    for f in range(4):
                        offsets.append(dict(region=m,group=j,station=y[j],poses=kind,estimator=est,fold=f,
                          east=q[j,f,0],north=q[j,f,1],error_m=err[j,f] if err is not None else '',
                          fit=A[j,y[j],f,k],held=B[j,y[j],f,k]))
    units=sorted(set(keys))
    W=np.array([[a==b for a in keys] for b in units],float)
    W/=W.sum(1,keepdims=True)
    rng=np.random.default_rng(52873)
    draws=[]
    for m in ms:
        ix=[i for i,u in enumerate(units) if u[0]==m]
        draws.append(rng.choice(ix,(20000,len(ix))))
    ix=np.concatenate(draws,1)
    def ci(x):return np.percentile((W@x)[ix].mean(1),[2.5,97.5])
    for (kind,est,field),a in col.items():
        x=np.concatenate(a)
        for ref in ['center','grid']:
            d=x-np.concatenate(col[kind,ref,field])
            lo,hi=ci(d)
            physics.append(dict(dataset=tag,poses=kind,estimator=est,field=field,reference=ref,mean=x.mean(),
               median=np.median(x),delta=d.mean(),station_delta=(W@d).mean(),lo=lo,hi=hi,higher=sum(d>1e-7)))
            if est=='continuous' and ref=='center':
                print(tag,kind,field,np.round([x.mean(),d.mean(),(W@d).mean(),lo,hi],5))
    if tag=='calibration':return
    data=list(csv.DictReader(open(tag+'.csv')))
    prior=list(csv.DictReader(open('../neighborhoods/'+('test' if tag=='simulation' else 'apollo')+'.csv')))
    old=[a for a in prior if a['model']=='base']
    for kind in ['fits','cond']:
        def rows(name):return [a for a in data if a['poses']==kind and a['method']==name]
        for a,b in zip(rows('base'),old,strict=True):
            assert all(a[k]==b[k] for k in ['region','group','station','choice'])
            np.testing.assert_allclose(float(a['confidence']),float(b['confidence']),atol=1e-6)
        for name in dict.fromkeys(a['method'] for a in data):
            r=rows(name)
            assert [(int(a['region']),int(a['station'])) for a in r]==keys
            hit=np.array([int(a['hit']) for a in r])
            base='center_only' if name.endswith('only') else 'base'
            d=hit-np.array([int(a['hit']) for a in rows(base)])
            lo,hi=ci(d)
            cnt=[sum(int(a['hit']) for a in r if a['region']==str(m)) for m in ms]
            stats={k:np.mean([float(a[k]) for a in r]) for k in ['loss','brier','confidence']}
            metrics.append(dict(dataset=tag,poses=kind,method=name,regions=' '.join(map(str,ms)),counts=' '.join(map(str,cnt)),
                n=len(r),correct=sum(hit),ref=base,gains=sum(d>0),losses=sum(d<0),station_accuracy=(W@hit).mean(),
                delta_low=lo,delta_high=hi,**stats))
            if name!='selected':print(tag,kind,name,sum(hit),sum(d>0),sum(d<0),np.round(list(stats.values()),5))
            if name=='continuous':
                for a,b in zip(rows('base'),r):
                    if a['choice']!=b['choice']:print('change',b['region'],b['group'],b['station'],a['choice'],b['choice'])
for group,name in [(train,'calibration'),(test,'simulation'),([15,16,17],'apollo')]:analyze(group,name)
save('metrics',metrics);save('prediction',physics);save('positions',offsets)
