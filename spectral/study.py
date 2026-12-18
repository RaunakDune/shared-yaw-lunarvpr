"""Calibration, frozen panorama evaluation and paired controls."""
import json,hashlib,sys
from contextlib import chdir
from pathlib import Path
import numpy as np
from reconstruct import reconstruct,profile,N
from spectrum import Bank
sys.path.insert(0,'../panorama')
import sequence as p
from sequence import e

lock=Path('freeze.sha256')
names=['mag','bispectrum','phase','full','mirror','largest','vector']
F=p.F
def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError(name)

def rotation(row):
    y,q,r=np.deg2rad(row[:3])
    c,s=np.cos,np.sin
    return (np.array([[c(y),0,s(y)],[0,1,0],[-s(y),0,c(y)]])@
            np.array([[1,0,0],[0,c(q),s(q)],[0,-s(q),c(q)]])@
            np.array([[c(r),-s(r),0],[s(r),c(r),0],[0,0,1]])).T

def inputs(m,texture):
    a=np.load(f'texture{m}.npz' if texture else f'links{m}.npz')
    if m<8:
        d=np.load(f'../panorama/pset{m}.npz')
        if not texture:assert d['pixels']==a['pixels']
        edge=a['edge'] if texture else d['edge']
        f=np.full(len(edge),F)
        groups=np.arange(144).reshape(12,12)
        T=np.load('../panorama/profiles_pan.npz')['T'][m]
    else:
        verify()
        assert np.load(f'../dense/evidence{m}.npz')['pixels']==a['pixels']
        path=Path('../TerrainPose' if m==15 else f'../apollo{m}')
        d=np.load(path/('labels.npz' if m==15 else 'validation.npz'))
        groups=[]
        for label in np.unique(d['pan']):
            ids=np.flatnonzero(d['pan']==label)
            groups.append(ids[np.argsort(d['frame'][ids])])
        T=np.load(path/'maps.npz')['merged' if m==15 else 'regional'][:,:,0]
        if m==15:
            edge=np.load(path/'observations.npz')['edge']
            f=np.full(len(edge),F)
        else:
            edge=d['nominal_edge'].copy()
            edge[d['has']]=d['film_edge']
            f=np.where(d['has'],512*60/54,F)
    return groups,edge,f,a['links'],T

def measure(m,texture=False,twelve=False,oracle=False):
    groups,edge,f,L,T=inputs(m,texture)
    bank=Bank(T)
    vec=p.match(edge,f,T)
    vec[edge[:,:,1].mean(1)<.1]=0
    a=[];stats=[]
    if oracle:
        assert m<8
        truth=np.load(f'../panorama/pset{m}.npz')['truth'].reshape(144,-1)
    for ids in groups:
        if twelve:ids=ids[np.linspace(0,len(ids)-1,12).round().astype(int)]
        if oracle:
            prof=profile({i:rotation(truth[i]) for i in ids},edge,f)
            parts=[] if prof is None else [(len(ids),*prof)]
        else:parts=reconstruct(ids,L,edge,f)
        stats.append([len(ids),len(parts),parts[0][0] if parts else 0,parts[0][2].mean() if parts else 0])
        a.append(np.vstack([bank.predict(parts),vec[ids].sum(0)/np.sqrt(len(ids))]))
    return np.array(a),p.labels(m,groups),np.array(stats)

def train():
    if lock.exists():raise ValueError('frozen')
    x,y,_=map(np.concatenate,zip(*(measure(m,True) for m in [0,2,4,6])))
    cfg={k:p.calibrate(10*x[:,i],y)*10 for i,k in enumerate(names)}
    Path('fit.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def run(tags,texture=False,twelve=False,oracle=False):
    cfg=json.loads(Path('fit.json').read_text())
    data=[]; info=[]; decisions=[]
    for m in tags:
        x,y,stats=measure(m,texture,twelve,oracle)
        z={k:x[:,i]*cfg[k] for i,k in enumerate(names)}
        if not texture and not oracle:
            with chdir('../panorama'):
                prev,truth=p.batches(m)
                key=12 if twelve or m<8 else 0
                beta=json.loads(Path('calibration.json').read_text())['12']
                assert np.array_equal(truth,y)
                for k in ['sky','pool','free']:
                    j=p.methods.index(k)
                    z[k]=prev[key][:,j]*beta[j]
            z['fusion']=.5*(z['full']+z['pool'])
        a={k:e.score(v,y) for k,v in z.items()}
        data.append((a,y))
        info.append(stats)
        if m>=15:
            print(m,[(k,int(v[:,0].sum())) for k,v in a.items()])
            for j,gt in enumerate(y):
                row=dict(mission=m,group=j,truth=gt,frames=int(stats[j,0]),parts=int(stats[j,1]),
                         largest_n=int(stats[j,2]),coverage=round(stats[j,3],4))
                for k,v in z.items():row[k]=int(v[j].argmax()) if sum(v[j]==v[j].max())==1 else -1
                decisions.append(row)
    t=np.concatenate(info)
    print('largest component median, fully linked groups, median coverage',np.median(t[:,2]),
          sum(t[:,2]==t[:,0]),np.median(t[:,3]))
    pooled={k:np.concatenate([v[k] for v,y in data]) for k in a}
    if 'sky' in pooled:e.show('spectral',pooled)
    else:
        for name,v in pooled.items():print(name,int(v[:,0].sum()),v[:,1:3].mean(0))
    if decisions:
        import csv
        with open('twelve.csv' if twelve else 'all.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(decisions[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(decisions)
        for k in ('pool','vector','mirror','mag'):e.paired(data,k)
        e.paired([({'full':a['fusion'],'pool':a['pool']},y) for a,y in data],'pool')
    return data

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:verify()
    for texture in (True,False):
        print('simulation with fixed angular texture' if texture else 'original simulation')
        run([1,3,5,7],texture)
    print('original simulation, true rotations diagnostic')
    run([1,3,5,7],oracle=True)
    if not sys.argv[1:]:
        for twelve in (False,True):
            print('Apollo',12 if twelve else 'all')
            run([15,16,17],twelve=twelve)
