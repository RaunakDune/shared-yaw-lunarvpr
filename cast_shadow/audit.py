"""Numerical and statistical checks for the frozen comparison."""
import csv
from study import *
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def check():
    verify()
    cfg=json.load(open('config.json'))
    for k,v in fit().items():
        if k=='weights':
            for key in v:np.testing.assert_allclose(v[key],cfg[k][key],atol=1e-7)
        elif k in methods:
            np.testing.assert_allclose(v['grid'],cfg[k]['grid'],atol=1e-7)
            for key in ['solo','positive','fused']:assert v[key]==cfg[k][key]
        else:np.testing.assert_allclose(v,cfg[k],atol=1e-7)
    old={Path(f).name:h for h,f in (l.split('  ') for l in Path('../morph_ot/archive.sha256').read_text().splitlines())}
    seen=set()
    for line in Path('archive.sha256').read_text().splitlines():
        h,name=line.split('  ')
        if 'query' in name:
            assert old[Path(name).name]==h
            seen.add(Path(name).name)
        if name.endswith('.py') or name.startswith('features'):
            v=Path(name).read_bytes()
            if name.endswith('.py'):v=v.rstrip()+b'\r\n'
            assert hashlib.sha256(v).hexdigest()==h,name
    support=[]
    for m in train+cal+test+missions:
        assert f'query{m}.npz' in seen
        d,g,y,sky,sun=load(m)
        assert np.isfinite(d['scores']).all() and np.all(d['scores'][~d['valid']]==0)
        n=d['count'][d['valid']].astype(float)
        truth=np.zeros(len(d['valid']),int)
        for i,a in enumerate(g):truth[a]=y[i]
        at=d['count'][np.arange(len(truth)),truth][d['valid']].astype(float)
        support.append(dict(region=m,frames=len(truth),valid=len(at),step=int(d['step']),
            min_coverage=d['coverage'].min(),all_mass=n.mean(),true_mass=at.mean(),
            low_mass=at[:,:12].mean(),high_mass=at[:,12:].mean(),nonzero=(at>0).mean()))
    save('support',support)
    p=read('predictions')
    old=[r for r in read('../morph_ot/predictions') if r['method']=='sky']
    masked=[r for r in p if r['method']=='sky']
    assert len(old)==len(masked)==100
    for a,b in zip(old,masked):
        for k in ['region','group','truth','pred']:assert a[k]==b[k]
    out=[]
    rng=np.random.default_rng(109341)
    for first,second in [('full','sky'),('full','local'),('full','unsigned'),('full','shift_common'),
         ('full','reverse_common'),('full','independent_common'),('full','fixed_common'),
         ('bundle_full','bundle'),('bundle_full','bundle_shift'),('equal','sky')]:
        boot=np.zeros((20000,3));delta=[]
        for m in missions:
            def arm(k):return [r for r in p if int(r['region'])==m and r['method']==k]
            x,y=arm(first),arm(second)
            ids=np.array([r['truth'] for r in x])
            assert list(ids)==[r['truth'] for r in y]
            d=np.array([[int(i['hit'])-int(j['hit']),float(i['bits'])-float(j['bits']),1] for i,j in zip(x,y)])
            delta.extend(d[:,0])
            u=np.stack([d[ids==j].sum(0) for j in np.unique(ids)])
            boot+=u[rng.integers(len(u),size=(len(boot),len(u)))].sum(1)
        lo,hi=np.percentile(boot[:,:2]/boot[:,2:],[2.5,97.5],axis=0)
        out.append(dict(first=first,reference=second,wins=delta.count(1),losses=delta.count(-1),
                       lo=lo[0],hi=hi[0],bits_lo=lo[1],bits_hi=hi[1]))
    save('paired',out)
    a=read('solar')
    sun=[]
    for k in dict.fromkeys(r['method'] for r in a):
        rows=[r for r in a if r['method']==k]
        sun.append(dict(method=k,count=len(rows),azimuth=sum(int(r['bin_hit']) for r in rows),
                       elevation=sum(int(r['elev_hit']) for r in rows),median=np.median([float(r['error']) for r in rows])))
    save('sun_summary',sun)
    summary=read('summary')
    for k in ['sky','full_only','full','shift_common','reverse_common','bundle','bundle_full']+methods[1:]:
        r=[a for a in summary if a['method']==k]
        print(k,[int(x['hits']) for x in r],round(float(r[-1]['bits']),4),round(float(r[-1]['brier']),4))
if __name__=='__main__':check()
