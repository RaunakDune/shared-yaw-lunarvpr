"""Simulation-trained evidence increments and a held-out two-station comparison."""
import contextlib,sys,json,hashlib
from pathlib import Path
from motion import *
sys.path.insert(0,'../confirm')
with contextlib.chdir('../confirm'):
    import planner as pl
    pc=json.load(open('config.json'))
from planner import old,soft,save
sets={'ordinary':old.test[:3],'Apollo':old.test[3:6],'south1':old.test[6:],'south2':pl.fresh}
def cases(name):
    m=int(name[1:])
    base=Path(dict(p='../visibility',f='../confirm',t='../orientation')[name[0]])
    d=np.load(base/f'feature{m}.npz')
    links=np.load(f'rotation_{name}.npz')
    assert links['pixels']==d['pixels']
    if m>=8:assert links['digest']==d['pixels']
    if m>=15:
        lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[]
        for val in np.unique(lab['pan']):
            g=np.flatnonzero(lab['pan']==val)
            groups.append(g[np.argsort(lab['frame'][g])])
    else:groups=np.arange(len(d['P'])).reshape(-1,12)
    with contextlib.chdir('../confirm'):samples=list(pl.load(name))
    P=d['P']
    for i,((x,q,v,t,e),yaw,sun) in enumerate(samples):
        with contextlib.chdir('../confirm'):field=pl.field(name,*sun)
        g=groups[i]
        assert len(x)==links['lengths'][i]
        np.testing.assert_array_equal(P[g,:,1],yaw)
        yield dict(name=name,i=i,x=x,q=q,v=v,yaw=yaw,t=t,e=e,field=field,
              pose=np.array([[rotation(p[1:]) for p in poses] for poses in P[g]]),links=links[str(i)])
def evidence(r,j):
    return old.view((r['x'][j],r['q'][j],r['v'][j]),pl.cfg,'mix')
def direct(r,scheme='pair'):
    # No motion stream and no observations beyond the acquired five are used here.
    n=len(r['v']);hist=[];z=0.
    for k in range(5):
        j=k if k<2 else pl.select(hist,n,p,r['field'],int(r['name'][1:])<15,pc,'terrain')[0]
        a,qual=evidence(r,j)
        z=z+a
        hist.append((j,r['v'][j],r['yaw'][j],qual))
        prior=pl.gain*z/np.sqrt(k+1)
        p=soft(prior)
    best,other=np.argsort(-prior,kind='stable')[:2]
    if scheme=='pair':
        left,d,F,iso=pl.forecast(n,hist,r['field'],int(r['name'][1:])<15)
        obs=pl.predict(F,pc,'terrain')
        a,b=obs[:,best],obs[:,other]
        delta=np.mean(((F[:,best]-F[:,other])/pc['scale'])**2,1)
        score=(np.sqrt(a*b)*(.1+1-np.exp(-delta))+.25*abs(a-b))*(.1+iso[:,best])*(1-np.exp(-d/.12))
        score[(left<.67*n)|(left>.92*n)]=-1
        j=int(left[score.argmax()])
    else:
        j=pl.select(hist,n,p,r['field'],int(r['name'][1:])<15,pc,'terrain')[0]
    return [h[0] for h in hist]+[j],prior,best,other
def signals(r,ids,mode):
    last=ids[-1];v=r['v']
    if mode.startswith('imu'):
        C=inertial(r['name'],r['i']%12,float(mode[3:]))
        rel={i:C[i].T@C[last] for i in ids}
    elif mode in ('none','fitted'):rel={}
    else:rel=graph(r['links'],ids,mode!='strict')
    a,gap,n,full=assess(ids,v,r['pose'],rel)
    z=evidence(r,last)[0]
    return np.stack([z,a],1),gap,n,full
def train():
    samples=[]
    for b in old.train:
        for r in cases(b):
            ids,prior,_,_=direct(r)
            for mode in ['bridge','imu1','imu5']:
                X,*_=signals(r,ids,mode)
                samples.append((prior,X,r['t']))
    a,X,y=map(np.array,zip(*samples))
    w=np.array([.5,.5])
    for _ in range(900):
        h=soft(a+X@w)
        h[np.arange(len(h)),y]-=1
        w=np.maximum(0,w-.15*(np.einsum('ij,ijk->k',h,X)/len(y)+.025*w))
    return w.tolist()
def inspect_case(r,c,scheme,mode):
    ids,prior,h,k=direct(r,scheme)
    w=ids[-1];valid=r['v']
    anchors=[j for j in ids[:-1] if valid[j]]
    X,gap,n,full=signals(r,ids,mode)
    if mode=='fitted':
        gap=min([abs((r['yaw'][j,h]-r['yaw'][w,h]+180)%360-180) for j in anchors],default=0)
        full=bool(anchors)
    update=X@c['weights']
    posterior=soft(prior+update)
    win=int(posterior.argmax()) if (posterior==posterior.max()).sum()==1 else -1
    ready=len(anchors)>=2 and valid[w] and prior[h]>prior[k]
    separated=full and gap>=55
    if mode in ['none','ungated']:separated=True
    if mode=='partial':separated=n>=1 and gap>=55
    # The winner must survive all alternatives. Never renormalize to the top two.
    ok=bool(ready and separated and win==h and update[h]>update[k])
    cost=w+1 if mode in ('bridge','partial','ungated') else len(ids)
    y=r['t']
    return dict(block=r['name'],group=r['i'],angle=round(r['e'],4),scheme=scheme,mode=mode,
       truth=y,order=' '.join(map(str,ids)),cost=cost,first=h,second=k,initial=soft(prior)[h],
       usable=int(valid[w]),ready=int(ready),links=n,complete=int(full),gap=gap,evidence=update[h]-update[k],
       confidence=posterior[h],decision=win,hit=int(win==y),right=int(h==y),eligible=int(ok),
       bits=-np.log2(posterior[y]),brier=((posterior-np.eye(len(prior))[y])**2).sum())
def fit():
    c=dict(weights=train())
    cal=[inspect_case(r,c,'pair',m) for b in old.cal for r in cases(b) for m in ['bridge','imu1','none']]
    c['grid']={}
    for m in ['bridge','imu1','none']:
        grid=[]
        for t in [.5,.6,.7,.75,.8,.85,.9,.95,.99,1.01]:
            a=[r for r in cal if r['mode']==m and r['eligible'] and r['confidence']>=t]
            grid.append([t,len(a),sum(1-r['right'] for r in a)])
        c['grid'][m]=grid
    # Calibrate confidence on the larger pool before the independent separation filter.
    c['threshold']=min(t for t,n,e in c['grid']['none'] if e<=.10*n)
    return c
if __name__=='__main__':
    c=fit()
    print(c)
    Path('config.json').write_bytes((json.dumps(c,indent=2)+'\n').encode())
