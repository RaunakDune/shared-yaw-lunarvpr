"""Check replay against the original pivot scores and measure paired outcomes."""
from score import np,csv,load,verify
verify()
metrics=[]
for tag,ms in [('simulation',[1,3,5,7]),('apollo',[15,16,17])]:
    rows=list(csv.DictReader(open(tag+'.csv')))
    ref={(r['region'],r['group']):r for r in csv.DictReader(open('../distant/'+tag+'.csv')) if r['method']=='pivot'}
    def data(k):return [r for r in rows if r['method']==k]
    base=data('pivot')
    for r in base:
        a=ref[r['region'],r['group']]
        assert a['choice']==r['choice'] and a['station']==r['station']
        np.testing.assert_allclose(float(r['confidence']),float(a['confidence']),atol=1e-7)
    units=sorted(set((r['region'],r['station']) for r in base))
    weight=np.array([[(r['region'],r['station'])==u for r in base] for u in units],float)
    weight/=weight.sum(1,keepdims=True)
    rng=np.random.default_rng(1823)
    draws=[]
    for m in ms:
        ids=[j for j,u in enumerate(units) if u[0]==str(m)]
        draws.append(rng.choice(ids,(20000,len(ids))))
    draws=np.concatenate(draws,1)
    for k in dict.fromkeys(r['method'] for r in rows):
        current=data(k)
        assert [(r['region'],r['group']) for r in current]==[(r['region'],r['group']) for r in base]
        hit=np.array([int(r['hit']) for r in current])
        diff=hit-np.array([int(r['hit']) for r in base])
        names=['loss','brier','confidence']
        stat=np.array([[float(r[s]) for s in names] for r in current])
        ci=np.percentile((weight@diff)[draws].mean(1),[2.5,97.5])
        counts=[sum(int(r['hit']) for r in current if int(r['region'])==m) for m in ms]
        print(tag,k,counts,hit.sum(),stat.mean(0).round(5),sum(diff>0),sum(diff<0),(weight@hit).mean(),ci)
        metrics.append(dict(tag=tag,method=k,regions=' '.join(map(str,ms)),counts=' '.join(map(str,counts)),
            correct=hit.sum(),n=len(hit),wins=sum(diff>0),losses=sum(diff<0),station_accuracy=(weight@hit).mean(),
            low=ci[0],high=ci[1],**dict(zip(names,stat.mean(0)))))
        if k=='joint':
            for i,r in enumerate(current):
                if r['choice']!=base[i]['choice']:print('change',base[i]['choice'],r)
    errors=[];fit=[];margins=[];coverage=[]
    for m in ms:
        U,y,a=load(m)
        raw=np.load(f'fit{m}.npz')
        coverage.extend(raw['mask'].mean(1))
        ids=np.arange(len(y))
        result=a[0,ids,y]
        fit.extend(result[:,0]-result[:,1])
        margins.extend(result[:,0]-np.where(np.eye(U.shape[1])[y]>0,-np.inf,a[0,:,:,0]).max(1))
        if m<8:
            sun=np.load(f'../semantic/scene{m}.npz')['sun'][:,m//2]
            errors.extend(np.c_[abs((result[:,2]-sun[:,0]+180)%360-180),abs(result[:,3]-sun[:,1]),result[:,3]-sun[:,1]])
    print(tag,'median true fit gain, true margin, min mean mask',np.median(fit),np.median(margins),min(coverage))
    if errors:print('solar median abs azimuth, abs elevation, signed elevation',np.median(errors,0))
with open('metrics.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=metrics[0],lineterminator='\n')
    w.writeheader();w.writerows(metrics)

# Exploratory test of whether fitting increases the true-station margin.
for ms in [[1,3,5,7],[15,16,17]]:
    summary=[]
    for m in ms:
        _,y,a=load(m)
        def measure(z):
            good=z[np.arange(len(y)),y]
            other=np.where(np.eye(z.shape[1])[y]>0,-np.inf,z).max(1)
            return np.stack([good-other,(good>other).astype(float)],1)
        summary.append(np.stack([measure(z) for z in (a[0,:,:,1],a[0,:,:,0],a[3,:,:,0])]))
    x=np.concatenate(summary,axis=1)
    print(ms,'initial/joint/reflected correct',x[:,:,1].sum(1),'median margins',np.median(x[:,:,0],1),
          'mean paired margin change',np.mean(x[1,:,0]-x[0,:,0]))
