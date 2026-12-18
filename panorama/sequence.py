"""Panorama localization from archived per-frame geometry. Run from panorama/."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from sky_vector import match
sys.path.insert(0,'../dense')
import evaluate as e

lock=Path('freeze.sha256')
F=256/np.tan(np.deg2rad(24.5))
prior=np.log([.5,.125,.125,.125,.125])
methods=['sky','vector','vote','pool','free','position','sun','full','scramble','fusion']
counts=[1,3,6,12]
def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError(name)

def dataset(m):
    if m<8:
        a=np.load(f'pset{m}.npz')
        groups=np.arange(144).reshape(12,12)
        edge=a['edge']
        f=np.full(len(edge),F)
        T=np.load('profiles_pan.npz')['T'][m]
        g=a['ground']
        assert np.all(a['truth'][:,:,3:7].std(1)<1e-9)
    else:
        verify()
        a=np.load(f'../multiscale/ms{m}.npz')
        g=a['ground'][:,:,:,:,0]
        path=Path('../TerrainPose' if m==15 else f'../apollo{m}')
        d=np.load(path/('labels.npz' if m==15 else 'validation.npz'))
        # Membership only. Station-bearing names are never passed to scoring.
        groups=[]
        for p in np.unique(d['pan']):
            ids=np.flatnonzero(d['pan']==p)
            groups.append(ids[np.argsort(d['frame'][ids])])
        assert len(np.unique(d['frame']))==len(d['pan']) and min(map(len,groups))>=12
        T=np.load(path/'maps.npz')['merged' if m==15 else 'regional'][:,:,0]
        if m==15:
            edge=np.load(path/'observations.npz')['edge']
            f=np.full(len(edge),F)
        else:
            edge=d['nominal_edge'].copy()
            edge[d['has']]=d['film_edge']
            f=np.where(d['has'],512*60/54,F)
    vis=a['vis']
    assert np.allclose(vis,edge[:,:,1].mean(1),atol=1e-5)
    P=a['pose']
    vec=match(edge,f,T)
    sky=P[...,0]
    v=g.astype(float).mean(3)
    fit=json.loads(Path('../multiscale/ms.json').read_text())['uniform']
    w=np.array(fit['w'])/fit['scale']
    b=sky*w[0]+v[...,:2]@w[1:3]
    a=b[...,None]+w[3]*v[...,2:]
    sky=sky[:,:,0].copy()
    for x in (sky,a,vec):
        x[vis<.1]=0
        assert np.isfinite(x).all()
    return groups,sky,vec,a

def labels(m,groups):
    if m<8:return np.arange(12)
    path=Path('../TerrainPose' if m==15 else f'../apollo{m}')
    d=np.load(path/('labels.npz' if m==15 else 'validation.npz'))
    names=list(np.load(path/'maps.npz')['station'])
    assert all(len(set(d['station'][idx]))==1 for idx in groups)
    return np.array([names.index(d['station'][idx[0]]) for idx in groups])

def pos(x):
    return np.logaddexp.reduce(x+prior,axis=-1)

def sun(x):
    return np.logaddexp.reduce(x,axis=-1)-np.log(16)

def predict(sky,vec,a):
    # a has axes frame, station, offset and Sun.
    n=len(a)
    pool=pos(a.max(3))
    winner=pool==pool.max(1,keepdims=True)
    vote=(winner*(winner.sum(1,keepdims=True)==1)).sum(0)
    common=a.sum(0)
    full=pos(sun(common))
    # Cycle world azimuth by 135 degrees between adjacent frames.
    scrambled=sum(np.roll(v.reshape(*v.shape[:2],2,8),3*i,axis=3).reshape(v.shape)
                  for i,v in enumerate(a))
    raw=dict(sky=sky.sum(0),vector=vec.sum(0),vote=vote,pool=pool.sum(0),
             free=pos(sun(a)).sum(0),position=pos(sun(a).sum(0)),
             sun=sun(pos(a.swapaxes(2,3)).sum(0)),full=full,
             scramble=pos(sun(scrambled)),fusion=full+5*vec.sum(0))
    return np.stack([raw[k] for k in methods])/np.sqrt(n)

def batches(m):
    groups,sky,vec,a=dataset(m)
    result={}
    for k in counts+([0] if m>=15 else []):
        selections=[idx if k==0 else idx[np.linspace(0,len(idx)-1,k).round().astype(int)] for idx in groups]
        result[k]=np.stack([predict(sky[ix],vec[ix],a[ix]) for ix in selections])
    y=labels(m,groups)
    if m<8:
        truth=np.load(f'pset{m}.npz')['truth'][:,0,3]
        post=np.stack([pos(a[ix,s].sum(0).T) for s,ix in enumerate(groups)])
        az=post.argmax(1)%8*45
        print('simulation block',m,'solar azimuth within 45 degrees at known station',
              int((abs((az-truth+180)%360-180)<=45).sum()))
    return result,y

def calibrate(z,y):
    z=z-z.max(1,keepdims=True)
    lo,hi=.001,20.
    for _ in range(50):
        t=(lo+hi)/2
        p=np.exp(t*z)
        grad=((p*z).sum(1)/p.sum(1)-z[np.arange(len(y)),y]).mean()+.005*t
        if grad>0:hi=t
        else:lo=t
    return (lo+hi)/2

def train():
    if lock.exists():raise ValueError('frozen')
    data=[batches(m) for m in [0,2,4,6]]
    y=np.concatenate([v for _,v in data])
    cfg={}
    for k in counts:
        z=np.concatenate([a[k] for a,_ in data])
        cfg[k]=[calibrate(z[:,i],y) for i in range(len(methods))]
    Path('calibration.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def evaluate(scores,y,beta):
    return {name:e.score(scores[:,j]*beta[j],y) for j,name in enumerate(methods)}

def report(real):
    cfg=json.loads(Path('calibration.json').read_text())
    tags=[15,16,17] if real else [1,3,5,7]
    raw=[batches(m) for m in tags]
    for k in counts+([0] if real else []):
        data=[(evaluate(r[k],y,cfg[str(k or 12)]),y) for r,y in raw]
        pooled={name:np.concatenate([r[name] for r,y in data]) for name in methods}
        e.show(('Apollo' if real else 'sim')+' '+str(k or 'all'),pooled)
        if k==12:
            for b in ('pool','position','free','scramble','sky'):e.paired(data,b)
        if real and k in (0,12):
            for m,(r,y) in zip(tags,data):
                print(m,[(name,int(r[name][:,0].sum())) for name in methods])
    return raw

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:verify()
    report(False)
    if not sys.argv[1:]:report(True)
