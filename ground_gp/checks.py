from trial import *
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def check():
    verify()
    cfg=json.load(open('config.json'))
    for k,v in fit().items():np.testing.assert_allclose(v,cfg[k],rtol=1e-6)
    # Remove final target bearings and change their sufficient statistics.
    for m in test+real:
        s=max(scenes(m),key=lambda s:len(s['n']))
        corrupt={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in s.items()}
        for k in ['x','y','d']:corrupt[k][s['end']]=42
        np.testing.assert_allclose(solve(s,cfg)[0],solve(corrupt,cfg)[0])
    pred=read('predictions')
    angles=read('angles')
    key=lambda r:(r['region'],r['group'],r['track'])
    old={key(r):r for r in read('../structure/controls')}
    a=[r for r in angles if int(r['region']) in real]
    assert len(a)==len(old)==3404
    for r in a:
        for k in ['tri','flat']:np.testing.assert_allclose(float(r[k]),float(old[key(r)][k]),atol=1e-7)
    out=[]
    for ms in [test,[15],[16],[17],real]:
        sub=[r for r in angles if int(r['region']) in ms]
        row=dict(regions='-'.join(map(str,ms)),tracks=len(sub))
        for k in list(sub[0])[3:]:row[k]=sum(float(r[k])<.015 for r in sub)
        print(row);out.append(row)
    save('predictive',out)
    for k in dict.fromkeys(r['method'] for r in pred):
        print(k,[int(r['hits']) for r in read('summary') if r['method']==k])
    rng=np.random.default_rng(99301)
    rows=[]
    for task,first,second in [('site','full','pivot'),('site','full','independent'),('site','bundle_full','bundle'),
            ('ray','full','flat'),('ray','full','independent'),('ray','capped','flat')]:
        total=np.zeros((20000,2));changes=[]
        for m in real:
            def arm(k):return [r for r in pred if r['method']==k and int(r['region'])==m]
            station=np.array([r['truth'] for r in arm('pivot')])
            if task=='site':
                delta=[int(i['hit'])-int(j['hit']) for i,j in zip(arm(first),arm(second))]
            else:
                delta=[]
                for g in range(len(station)):
                    z=[r for r in a if int(r['region'])==m and int(r['group'])==g]
                    delta.append(float(np.mean([int(float(r[first])<.015)-int(float(r[second])<.015) for r in z])))
            changes.extend(delta)
            d=np.c_[delta,np.ones(len(delta))]
            u=np.stack([d[station==s].sum(0) for s in np.unique(station)])
            total+=u[rng.integers(len(u),size=(len(total),len(u)))].sum(1)
        lo,hi=np.percentile(total[:,0]/total[:,1],[2.5,97.5])
        rows.append(dict(task=task,first=first,second=second,wins=sum(x>0 for x in changes),losses=sum(x<0 for x in changes),mean=np.mean(changes),lo=lo,hi=hi))
    save('paired',rows)
    a=[r for r in read('inverse_depth') if r['truth']]
    y,x,f,s=np.array([[float(r[k]) for k in ['truth','estimate','flat','sd']] for r in a]).T
    print('simulation',len(y),'MAE posterior,flat',abs(y-x).mean(),abs(y-f).mean(),'95% coverage',np.mean(abs(y-x)<1.96*s))
if __name__=='__main__':check()
