"""Calibrate on even simulation regions, then score the frozen study."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
temps=[4,16,64,256]
weights=[0,.5,1,2,4,8,16,32,64]
def distance(m):
    lat,lon=np.deg2rad(np.load('../metric/ridgebank.npz')['ll'+str(m)]).T
    X=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
    return 3474.8*np.arcsin(np.linalg.norm(X[:,None]-X,axis=2)/2)

def load(m):
    a=np.load(f'../inverse/prior{m}.npz')
    S=np.load(f'sample{m}.npz')['S'].astype(float)
    U=a['U']
    assert S.shape==(*U.shape,2,7,16,2,2) and np.isfinite(S).all()
    return U,a['y'],S

def logp(U):
    d=U-U.max(1,keepdims=True)
    return d-np.log(np.exp(d).sum(1,keepdims=True))

def pooled(S,b):
    x=S.reshape(*S.shape[:2],-1,2)
    if b=='max':return x.max(2)
    if b==0:return x.mean(2)
    top=x.max(2,keepdims=True)
    return top[:,:,0]+np.log(np.exp(b*(x-top)).mean(2))/b

def contrast(A,c):
    return A[...,0]-c*A[...,1]

def hardest(U,y,m):
    D=distance(m)[y].copy()
    D[np.arange(len(y)),y]=np.inf
    near=np.argsort(D,axis=1)[:,:3]
    ranks=np.take_along_axis(U,near,axis=1).argmax(1)
    return near[np.arange(len(y)),ranks]

def calibrate():
    assert not Path('freeze.sha256').exists()
    ms=[0,2,4,6]
    scenes=[load(m) for m in ms]
    neg=np.concatenate([hardest(u,y,m) for m,(u,y,s) in zip(ms,scenes)])
    U,y,S=[np.concatenate(a) for a in zip(*scenes)]
    r=np.arange(len(y))
    assert np.all(neg!=y)
    options={}
    for b in temps+['max']:
        A=pooled(S,b)
        for c in [0,.5,1]:
            for w in weights:
                D=w*contrast(A,c)
                for name,z in [('add',U+D),('only',D)]:
                    full=float(-logp(z)[r,y].mean())
                    pair=float(np.logaddexp(0,z[r,neg]-z[r,y]).mean())
                    if name=='only' and b=='max':continue
                    for method,loss in [('hard',(full+pair)/2),('plain',full)]:
                        if name=='only' and method=='plain':
                            options.setdefault('only_plain',[]).append(dict(b=b,c=c,w=w,loss=full,full=full,pair=pair))
                            continue
                        label='only' if name=='only' else method+('_max' if b=='max' else '')
                        options.setdefault(label,[]).append(dict(b=b,c=c,w=w,loss=loss,full=full,pair=pair))
    cfg={}
    for k,rows in options.items():
        cfg[k]=min(rows,key=lambda a:a['loss'])
        cfg[k+'_positive']=min((a for a in rows if a['w']),key=lambda a:a['loss'])
        print(k,cfg[k])
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

def models(U,S,m,cfg):
    old=np.load(f'../inverse/fit{m}.npz')['result']
    out=dict(pivot=U,optimized=U+4*old[0,:,:,0])
    for k,d in cfg.items():
        out[k]=(0 if k.startswith('only') else U)+d['w']*contrast(pooled(S,d['b']),d['c'])
    d=cfg['hard_positive']
    for k,X,b in [('regional',S[:,:,:1],d['b']),('local',S[:,:,1:],d['b']),
                  ('fixed',S[:,:,:,:1],d['b']),('mean',S,0),('peak',S,'max'),
                  ('mirror',S[...,::-1],d['b'])]:
        out[k]=U+d['w']*contrast(pooled(X,b),d['c'])
    out['raw']=U+d['w']*pooled(S,d['b'])[...,0]
    return out

def evaluate(ms,tag):
    verify()
    cfg=json.load(open('config.json'))
    rows=[]
    for m in ms:
        U,y,S=load(m)
        predictions=models(U,S,m,cfg)
        negatives=hardest(U,y,m)
        for k,z in predictions.items():
            for j,(a,t,n) in enumerate(zip(logp(z),y,negatives)):
                q=np.exp(a);choice=q.argmax() if sum(a==a.max())==1 else -1
                rows.append(dict(region=m,group=j,station=t,method=k,choice=choice,
                                 hit=int(choice==t),loss=-a[t],brier=1-2*q[t]+q@q,confidence=q.max(),
                                 negative=n,km=distance(m)[t,n],pair_hit=int(a[t]>a[n]),
                                 pair_loss=np.logaddexp(0,a[n]-a[t])))
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    if sys.argv[1:]==['train']:calibrate()
    else:
        evaluate([1,3,5,7],'simulation')
        evaluate([15,16,17],'apollo')
