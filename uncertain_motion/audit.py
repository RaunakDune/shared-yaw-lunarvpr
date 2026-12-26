"""Checks after the test. NumPy only. python audit.py"""
from report import *
import csv
ROOT=HERE.parent
def rows(p):return list(csv.DictReader(open(p)))
if __name__=='__main__':
    import freeze
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];assert not bad,bad;print('frozen files unchanged')
    # the archived controls give the same Apollo posteriors as the earlier study
    old={(r['block'],r['group'],r['method']):r for r in rows(ROOT/'trajectory/test.csv') if int(r['block'])>=15};mine=load(APOLLO);n=0
    for r in mine:
        k={'soft_frozen_dense':'old_dense','skyline_frozen':'old_single','rigid_frozen_dense':'joint_dense','integral_frozen':'joint_single'}.get(r['method'])
        if k:
            o=old[str(r['block']),str(r['group']),k];assert int(o['pred'])==r['pred'] and abs(float(o['bits'])-r['bits'])<1e-8,(r,o);n+=1
    print('archived Apollo control posteriors matched',n)
    # test set composition
    x=load(SOUTH);u={(r['block'],r['arm'],r['group']) for r in x};assert len(u)==576;assert {r['sun'] for r in x}=={.15,.45,.85};assert len({(r['block'],r['station']) for r in x})==96
    for m in SOUTH:
        for j in range(8):
            for l in range(3):
                d=np.load(DATA/f'obs{m}_{j}_{l}.npz');v=(d['edge'][:,:,:,1].mean(2)>=.1).sum(1)
                for arm in (0,1):assert [r['views'] for r in x if r['block']==m and r['arm']==arm and r['group']==3*j+l and r['method']=='skyline']==[int(v[arm])]
    blind=[r for r in x if r['views']==0];assert all(r['tie'] and abs(r['bits']-3)<1e-9 for r in blind);print('test sweeps',len(u),'without a skyline',len(blind)//len({r['method'] for r in x}))
    D=[tuple(np.load(DATA/f'obs{m}_{j}_{l}.npz')['digest']) for m in SOUTH for j in range(8) for l in range(3)];assert len({a for d in D for a in d})==576;print('all rendered image streams distinct')
    sites=[np.load(DATA/f'obs{m}_{j}_0.npz')['site'] for m in SOUTH for j in range(8)];lat=np.array([s[2] for s in sites]);print('station latitudes %.2f to %.2f'%(lat.min(),lat.max()))
