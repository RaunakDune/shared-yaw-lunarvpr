from evaluate_tracks import *
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def audit():
    verify()
    cfg=json.load(open('config.json'))
    np.testing.assert_allclose(learn(),cfg['model'],atol=1e-7)
    np.testing.assert_allclose(fit()['grid'],cfg['grid'],atol=1e-7)
    w=np.array(cfg['model'])
    for ms in [train,cal,test]:
        a,y=depthdata(ms)
        q=sigmoid(a@w)
        print(ms,'depth n, observed, expected, Brier',len(y),y.mean(),q.mean(),np.mean((q-y)**2))
    data=read('predictions')
    rng=np.random.default_rng(4732)
    rows=[]
    for a,b in [('full','pivot'),('full','reverse'),('bundle_full','bundle')]:
        total=np.zeros((20000,3));diff=[]
        for m in real:
            def select(k):return [r for r in data if r['method']==k and int(r['region'])==m]
            x,y=select(a),select(b)
            assert [r['truth'] for r in x]==[r['truth'] for r in y]
            d=np.array([[int(i['hit'])-int(j['hit']),float(i['bits'])-float(j['bits']),1] for i,j in zip(x,y)])
            diff.extend(d[:,0])
            station=np.array([r['truth'] for r in x])
            u=np.stack([d[station==s].sum(0) for s in np.unique(station)])
            total+=u[rng.integers(len(u),size=(len(total),len(u)))].sum(1)
        bounds=np.percentile(total[:,:2]/total[:,2:], [2.5,97.5],axis=0)
        rows.append(dict(method=a,reference=b,wins=diff.count(1),losses=diff.count(-1),lo=bounds[0,0],hi=bounds[1,0],bits_lo=bounds[0,1],bits_hi=bounds[1,1]))
    save('paired',rows)
    for ms in [test,[15],[16],[17],real]:
        def subset(k):return [r for r in read(k) if int(r['region']) in ms]
        support=subset('support')
        tracks=subset('last_view')
        print(ms,{k:sum(int(r[k]) for r in support) for k in ['tracks','multi','valid','testable','support','active']})
        if tracks:
            x,y=np.array([[float(r[k]) for k in ['error','rotation']] for r in tracks]).T
            print('connected, under .015 vs rotation, wins, invalid sentinel',len(x),sum(x<.015),sum(y<.015),sum(x<y),sum(x==1))
    for k in arms+['bundle','bundle_full','bundle_reverse']:
        a=[r for r in read('summary') if r['method']==k]
        print(k,[int(r['hits']) for r in a],*[round(float(v),6) for v in (a[0]['bits'],a[-1]['bits'],a[-1]['brier'])])
if __name__=='__main__':audit()
