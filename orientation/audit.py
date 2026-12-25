"""Integrity, calibration and follow-up checks. Run after study.py."""
from study import *
from datetime import datetime
def table(f):
    return {Path(n).name:h for h,n in (l.split('  ',1) for l in Path(f).read_text().splitlines())}
def check():
    f=fit()
    cfg=json.load(open('config.json'))
    for k in f:
        if isinstance(f[k],dict):
            for key in f[k]:np.testing.assert_allclose(f[k][key],cfg[k][key],atol=1e-8)
        else:np.testing.assert_allclose(f[k],cfg[k],atol=1e-8)
    old=table('../cast_shadow/archive.sha256')
    now=table('archive.sha256')
    for name,h in now.items():
        if name in old:assert old[name]==h,name
        if name.startswith(('feature','sites','common')) or name.endswith('.py') or name=='solar.csv':
            data=Path(name).read_bytes()
            if name.endswith('.py'):
                # PowerShell appended a line terminator after each upload edit.
                variants=[data.rstrip()+end for end in [b'\r\n',b'\n\r\n',b'\r\n\r\n',b'\r\n\r\n\r\n']]
                assert any(hashlib.sha256(v).hexdigest()==h for v in variants),name
                continue
            assert hashlib.sha256(data).hexdigest()==h,name
    for m in dev+ordinary+apollo+polar:
        assert f'feature{m}.npz' in now and f'query{m}.npz' in now
        for j in range(load(m)[0].shape[1]):assert f'grid{m}_{j}.npz' in now
    errors=[]
    for m in apollo:
        rows=[r for r in read('solar') if int(r['mission'])==m]
        block=Path(f'horizons{m}.txt').read_text().split('$$SOE')[1].split('$$EOE')[0]
        for line in block.strip().splitlines():
            v=line.split(',')
            utc=datetime.strptime(v[0].strip(),'%Y-%b-%d %H:%M:%S.%f').isoformat()
            for r in rows:
                if r['utc']==utc:
                    errors.append(dict(mission=m,group=r['group'],utc=utc,
                        az_error=float(r['az'])-float(v[3]),el_error=float(r['el'])-float(v[4])))
    assert len(errors)==52
    save('ephemeris_error',errors)
    for k in ['az_error','el_error']:
        e=max(abs(r[k]) for r in errors)
        assert e<.1
        print(k,e)
    rows=read('predictions')
    for m in apollo:
        oldsky=[r for r in read('../cast_shadow/predictions') if r['method']=='sky' and int(r['region'])==m]
        newsky=[r for r in rows if r['method']=='sky' and int(r['region'])==m]
        assert len(newsky)==len(oldsky)
        for a,b in zip(oldsky,newsky):
            assert a['pred']==b['pred'] and a['truth']==b['station']
    consistency=[]
    for method in ['sky','axis','signed','joint','shift','opposite','joint_alone','axis_alone']:
        for m in polar:
            sites=np.loadtxt(f'sites{m}.csv',delimiter=',')
            assert sites.shape==(12,4)
            assert np.max(np.abs(sites[:,2]-sites[:,0]))<.19
            for j in range(12):
                A=[r for r in rows if int(r['region'])==m and r['method']==method and int(r['station'])==j]
                assert len(A)==3
                consistency.append(dict(region=m,station=j,method=method,all_correct=int(all(int(r['hit']) for r in A)),
                    stable=int(len({r['pred'] for r in A})==1 and A[0]['pred']!='-1'),correct=sum(int(r['hit']) for r in A)))
    save('consistency',consistency)
    for k in dict.fromkeys(a['method'] for a in consistency):
        v=[r for r in consistency if r['method']==k]
        print(k,sum(r['all_correct'] for r in v),sum(r['stable'] for r in v))
if __name__=='__main__':check()
