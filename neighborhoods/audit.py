"""Verify source separation, masks, outputs and paired comparisons."""
from fit import *
verify()

def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)

info=[]
def unit(ll):
    lon,lat=np.deg2rad(ll).T
    return np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
for m in train+test:
    a=np.load(f'block{m}.npz')
    u,y,s,d=load(m)
    assert np.all(np.bincount(y)==2) and np.isclose(d[d>0].min(),80)
    assert s.shape==(24,12,7,16,2,2)
    assert np.all(np.linalg.norm(a['pos']-a['xy'][y],axis=1)<22)
    assert np.all(s.reshape(len(y),-1).std(1)>1e-6)
    assert np.all(a['mask'].sum((1,2,3))>0)
    np.testing.assert_allclose(np.min(d+1e6*np.eye(12),axis=1).min(),80)
    info.append(dict(block=m,split='calibration' if m in train else 'test',site=str(a['site']),step=int(a['step']),
             longitude=a['lonlat'][0],latitude=a['lonlat'][1],relief_sd=float(a['relief']),row=int(a['row']),
             column=int(a['col']),source=str(a['source']),sha256=str(a['digest'])))
save('sources',info)
assert len(set(r['sha256'] for r in info))==12
x=unit(np.array([[r['longitude'],r['latitude']] for r in info]))
ap=unit(np.concatenate([np.load('../metric/ridgebank.npz')['ll'+str(m)][:,::-1] for m in [15,16,17]]))
for group in [x[6:],ap]:
    print('min km to train center',3474.8*np.arcsin(np.linalg.norm(x[:6,None]-group,axis=2).min()/2))
metrics=[];bands=[]
for ms,tag in [(test,'test'),([15,16,17],'apollo')]:
    rows=list(csv.DictReader(open(tag+'.csv')))
    archive=np.load(tag+'.npz')
    def select(k):return [r for r in rows if r['model']==k]
    base=select('base')
    if tag=='apollo':
        ref=[r for r in csv.DictReader(open('../inverse/apollo.csv')) if r['method']=='pivot']
        assert len(ref)==len(base)==52
        for r,a in zip(base,ref):
            assert all(a[k]==r[k] for k in ['choice','region','group','station'])
            np.testing.assert_allclose(float(a['confidence']),float(r['confidence']),atol=1e-6)
    keys=sorted(set((int(r['region']),int(r['station'])) for r in base))
    W=np.array([[key==(int(r['region']),int(r['station'])) for r in base] for key in keys],float)
    W/=W.sum(1,keepdims=True)
    rng=np.random.default_rng(13389)
    draws=[]
    for m in ms:
        ix=[j for j,k in enumerate(keys) if k[0]==m]
        draws.append(rng.choice(ix,(20000,len(ix))))
        U,y,S,D=load(m)
        theta=json.load(open('config.json'))['distance']['theta']
        A=pairs(features(S),D)@theta
        np.testing.assert_allclose(A,-A.transpose(0,2,1),atol=1e-9)
        prior=archive['base'+str(m)]
        delta=archive['distance'+str(m)]-prior
        p=np.exp(logp(prior))
        np.testing.assert_allclose(((delta[:,:,None]-delta[:,None,:]-A)*p[:,None,:]).sum(2),0,atol=1e-8)
    draws=np.concatenate(draws,1)
    for name in dict.fromkeys(r['model'] for r in rows):
        cur=select(name)
        assert all(r['choice']!='-1' for r in cur)
        hit=np.array([int(r['hit']) for r in cur])
        count=[sum(int(r['hit']) for r in cur if int(r['region'])==m) for m in ms]
        stats={k:np.mean([float(r[k]) for r in cur]) for k in ['loss','brier','confidence','error_m']}
        for ref in ['base','shared']:
            diff=hit-np.array([int(r['hit']) for r in select(ref)])
            lo,hi=np.percentile((W@diff)[draws].mean(1),[2.5,97.5])
            metrics.append(dict(dataset=tag,model=name,reference=ref,regions=' '.join(map(str,ms)),hits=' '.join(map(str,count)),
                     n=len(hit),correct=hit.sum(),station_accuracy=(W@hit).mean(),wins=sum(diff>0),losses=sum(diff<0),
                     delta_low=lo,delta_high=hi,**stats))
            if ref=='base' or name=='distance':print(tag,name,ref,count,hit.sum(),sum(diff>0),sum(diff<0),np.round(list(stats.values()),5),lo,hi)
        if name=='distance':
            for a,b in zip(base,cur):
                if a['choice']!=b['choice']:print('changed',a['region'],a['group'],a['station'],a['choice'],b['choice'])
        for low,high in [(0,175),(175,450),(450,1200),(1200,np.inf)]:
            acc=[];loss=[];n=0
            for m in ms:
                _,y,_,D=load(m)
                z=archive[name+str(m)]
                for t,v in zip(y,z):
                    j=(D[t]>low)&(D[t]<=high)
                    if j.any():
                        n+=j.sum()
                        acc.append(np.mean(v[t]>v[j]))
                        loss.append(np.logaddexp(0,v[j]-v[t]).mean())
            if n:bands.append(dict(dataset=tag,model=name,lower=low,upper=high,queries=len(acc),pairs=n,
                                   accuracy=np.mean(acc),loss=np.mean(loss)))
save('metrics',metrics);save('bands',bands)
