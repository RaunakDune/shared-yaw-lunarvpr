"""Numerical and statistical checks for the frozen comparison."""
import csv
from study import *
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def check():
    verify()
    cfg=json.load(open('config.json'))
    for k,v in fit().items():
        if k in methods:
            for name in v:np.testing.assert_allclose(v[name],cfg[k][name],atol=1e-8)
        else:np.testing.assert_allclose(v,cfg[k],atol=1e-8)
    for line in Path('archive.sha256').read_text().splitlines():
        h,name=line.split('  ')
        if name.endswith('.py') or name.startswith('costs') or name=='learned.json':
            v=Path(name).read_bytes()
            if name.endswith('.py') and name!='patches.py':v=v.rstrip()+b'\r\n'
            assert hashlib.sha256(v).hexdigest()==h,name
    for m in cal+test+missions:
        d=load(m)[0]
        for k in methods[:-2]:
            assert np.isfinite(d[k]).all()
            assert np.max(abs(d[k].sum(1)))<2e-5
            assert np.all(d[k][~d['valid']]==0)
    print('valid',sum(int(load(m)[0]['valid'].sum()) for m in missions))
    p=read('predictions')
    old=[r for r in read('../semantic/apollo') if r['condition']=='grid']
    masked=[r for r in p if r['method']=='sky' and int(r['region']) in missions]
    print('sky matches',sum(a['sky']==b['pred'] for a,b in zip(old,masked)))
    assert len(old)==len(masked)==52
    for a,b in zip(old,masked):
        assert (a['region'],a['group'],a['station'])==(b['region'],b['group'],b['truth'])
    out=[]
    rng=np.random.default_rng(109341)
    for first,second in [('full','sky'),('full','balanced'),('full','aligned'),('full','mirror_common'),
            ('full','independent_common'),('full','axial'),('bundle_full','bundle'),('bundle_full','bundle_mirror')]:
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
    for k in ['sky','full','full_only','balanced','aligned','axial','signed','average','independent','unordered','fine','coarse','uniform','mirror_common','bundle','bundle_full','bundle_mirror']:
        r=[a for a in summary if a['method']==k]
        print(k,[int(x['hits']) for x in r],round(float(r[-1]['bits']),4),round(float(r[-1]['brier']),4))
if __name__=='__main__':check()
