"""Verify provenance, fit and acquisition order. Test-only pose checks are separate."""
from evaluate import *
import csv
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def hashes(path):
    return {n:h for h,n in (l.split('  ',1) for l in Path(path).read_text().splitlines())}
def audit():
    c=json.load(open('config.json'))
    for k,v in fit().items():np.testing.assert_allclose(v,c[k],atol=1e-8)
    src={folder:{Path(f).name:h for f,h in hashes('../'+folder+'/archive.sha256').items()}
         for folder in ['cast_shadow','orientation','visibility']}
    for f,h in {**hashes('archive.sha256'),**hashes('previous.sha256')}.items():
        path=Path(f)
        if f.startswith('../') and path.name.startswith('grid'):
            assert src[path.parent.name][path.name]==h,f
        elif f.endswith('.py'):
            assert any(hashlib.sha256(path.read_bytes().rstrip()+end).hexdigest()==h
                for end in [b'\n\r\n',b'\r\n',b'\r\n\r\n']),f
        elif f.startswith(('feature','quality','map','sites')):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h,f
    oldsteps={(r['block'],int(r['group'])):r for r in read('../visibility/steps.csv')
              if r['method']=='mix_active' and int(r['frames'])==6}
    results={(r['block'],int(r['group']),r['method']):r for r in read('decisions.csv')}
    count=0
    for b in regions:
        if b in fresh:
            m=int(b[1:])
            assert hashes('archive.sha256')[f'query{m}.npz']==np.load(f'quality_p{m}.npz')['sha']
            loc=np.loadtxt(f'sites{m}.csv',delimiter=',')
            assert loc.shape==(12,4) and np.all(abs(loc[:,2]+86)<.19)
        for i,((x,q,v,y,e),yaw,sun) in enumerate(load(b)):
            for key in ['terrain','active']:
                r=results[b,i,key]
                ids=list(map(int,r['order'].split()))
                assert len(set(ids))==6 and ids[:2]==[0,1]
                if key=='active' and b not in fresh:
                    assert oldsteps[b,i]['order']==r['order']
                if key=='terrain':
                    assert ids[5]>=.67*len(v) and max(ids[:5])<=.5*len(v)
                seen=[]
                def sealed(j):
                    assert j==ids[len(seen)]
                    seen.append(j)
                    if len(seen)==6:
                        return np.zeros_like(x[j]),np.zeros_like(q[j]),False,np.zeros_like(yaw[j])
                    return x[j],q[j],v[j],yaw[j]
                a=trial(len(v),sealed,field(b,*sun),int(b[1:])<15,c,key)
                assert seen==ids and a['leader']==int(r['leader']) and a['witness']==-1
                np.testing.assert_allclose(a['first'],float(r['first']))
                count+=1
    print('Withheld-frame checks',count)
if __name__=='__main__':audit()
