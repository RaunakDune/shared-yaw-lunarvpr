"""Verify the freeze, numerical invariants and pair ranks."""
from channel import *
import hashlib
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

def distance(m):
    lat,lon=np.deg2rad(np.load('../metric/ridgebank.npz')['ll'+str(m)]).T
    X=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
    return 3474800*np.arcsin(np.linalg.norm(X[:,None]-X,axis=2)/2)

def audit():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    c=json.loads(Path('config.json').read_text())
    rerun=fit()
    assert c['sigma']==rerun['sigma']
    np.testing.assert_allclose(c['bits'],rerun['bits'],atol=1e-6)
    for m in train+test+missions:
        H=bank(m)
        assert np.isfinite(H).all()
        if m<12:
            raw=np.load(f'bank{m}.npz')['H'][:,0,0]
            assert abs(raw-np.load(f'../neighborhoods/block{m}.npz')['map_sky']).max()<.2
    M,_=make(np.zeros((9,5,9,72)),np.arange(10),2)
    np.testing.assert_allclose(np.exp(logp(M,np.ones((2,10)))),1/9)
    assert abs(fano(np.log2(9),9)-8/9)<1e-7
    rows=read('limits')
    assert len(rows)==9*15
    for r in rows:
        assert 0<=float(r['lower95'])<=float(r['fano'])<=float(r['error'])+1e-8
    pred=read('predictions')
    pairs=read('pairs')
    assert len(pred)==144*6+52*9 and len(pairs)==146*6
    misses=[]
    for m in missions:
        d=distance(m)
        group=[x for x in pred if int(x['region'])==m and x['case']=='pivot100']
        assert len(group)==[14,16,22][m-15]
        tab=sorted([x for x in pairs if int(x['mission'])==m and x['arc']=='240'],
                   key=lambda x:-float(x['error']))
        for x in group:
            i,j=int(x['truth']),int(x['choice'])
            if i==j:continue
            rank,r=next((k,r) for k,r in enumerate(tab,1) if {int(r['a']),int(r['b'])}=={i,j})
            misses.append(dict(mission=m,group=x['group'],truth=i,choice=j,meters=d[i,j],
                rank=rank,total=len(tab),quarter=int(rank<=math.ceil(len(tab)/4)),
                distance_rank=int((d[np.triu_indices(len(d),1)]<=d[i,j]).sum()),
                error=r['error'],se=r['se'],genie=r['genie']))
    assert len(misses)==6
    save('misses',misses)
    print('Verified inputs, simulation fit, entropy bounds, 52 full predictions and 876 pair comparisons.')
if __name__=='__main__':audit()
