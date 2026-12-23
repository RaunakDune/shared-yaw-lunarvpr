from compare import *

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

def verify():
    cfg=json.load(open('config.json'))
    rep=fit()
    for k in rep:
        for name,v in rep[k].items():np.testing.assert_allclose(cfg[k][name],v)
    for line in Path('archive.sha256').read_text().splitlines():
        h,f=line.split('  ')
        file=Path(f)
        if f=='dino.pth':assert h=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
        if file.exists():
            data=file.read_bytes()
            # The uploaded source ended in CRLF. Git copy ends in LF.
            if f in ('extract.py','learn.py'):
                assert data.endswith(b'\n')
                data=data[:-1]+b'\r\n'
            assert hashlib.sha256(data).hexdigest()==h,f
    for m in train+test+missions:
        P,F,g,y=inputs(m)
        for name in names:
            assert F[name].shape==(*P.shape[:2],24,2)
            assert np.isfinite(F[name]).all() and abs(F[name]).max()<1.0001
        if m in missions:
            loc=Path('../TerrainPose' if m==15 else f'../apollo{m}')
            d=np.load(loc/('labels.npz' if m==15 else 'validation.npz'))
            stations=np.load(loc/'maps.npz')['station']
            for ids,s in zip(g,y):assert set(d['station'][ids])=={stations[s]}
        # A common yaw is equivariant to cyclic relabeling of all bearings.
        p=P[:4].copy()
        z={k:v[:4] for k,v in F.items()}
        q=p.copy();q[...,1]+=45
        w={k:np.roll(v,3,axis=2) for k,v in z.items()}
        for (k,h,a),(l,t,b) in zip(cues(p,z,cfg['std']),cues(q,w,cfg['std'])):
            assert k==l and h==t
            np.testing.assert_allclose(a,b,atol=1e-8)
    assert len(read('panoramas'))==100*len(cfg['best'])
    assert len(read('frames'))==(1184+576)*len(cfg['best'])

def paired():
    rows=read('panoramas')
    rng=np.random.default_rng(71839)
    stats=[]
    def table(m,k):
        return {int(r['index']):(int(r['truth']),float(r['hit']),float(r['bits']))
            for r in rows if int(r['region'])==m and r['method']==k}
    for method in json.load(open('config.json'))['best']:
        sums=np.zeros((20000,3))
        deltas=[]
        for m in missions:
            a,b=table(m,'terrain_shared'),table(m,method)
            assert a.keys()==b.keys() and all(a[i][0]==b[i][0] for i in a)
            d=np.array([[a[i][1]-b[i][1],a[i][2]-b[i][2],1] for i in a])
            deltas.extend(d[:,0])
            s=np.array([a[i][0] for i in a])
            clusters=np.array([d[s==j].sum(0) for j in sorted(set(s))])
            n=len(clusters)
            sums+=clusters[rng.integers(n,size=(len(sums),n))].sum(1)
        lo,hi=np.percentile(sums[:,:2]/sums[:,2,None],[2.5,97.5],axis=0)
        stats.append(dict(baseline=method,wins=deltas.count(1),losses=deltas.count(-1),
                         low=lo[0],high=hi[0],loss_low=lo[1],loss_high=hi[1]))
    save('paired',stats)

if __name__=='__main__':
    verify()
    paired()
    print('Verified learned inputs, calibration, station order, dimensions, yaw equivariance and counts.')
