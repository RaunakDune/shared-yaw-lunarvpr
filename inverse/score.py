"""Simulation calibration, then frozen station predictions from cached GPU scores."""
import numpy as np
import csv,sys,json,hashlib
from pathlib import Path
grid=[0,.5,1,2,4,8,16,32,64,128]
def load(m):
    d=np.load(f'prior{m}.npz')
    a=np.load(f'fit{m}.npz')['result']
    U,y=d['U'],d['y']
    assert a.shape==(4,*U.shape,7) and np.isfinite(a).all()
    assert np.all(a[...,0]>=a[...,1])
    return U,y,a

def logp(U):
    x=U-U.max(1,keepdims=True)
    return x-np.log(np.exp(x).sum(1,keepdims=True))

def train():
    assert not Path('freeze.sha256').exists()
    U,y,A=zip(*(load(m) for m in (0,2,4,6)))
    Z=np.concatenate(A,1)[0,:,:,0]
    U=np.concatenate(U);y=np.concatenate(y)
    cfg=dict(grid=grid)
    for name,v in [('joint',U),('only',0)]:
        loss=[-logp(v+w*Z)[np.arange(len(y)),y].mean() for w in grid]
        cfg[name]=dict(loss=list(map(float,loss)),best=grid[np.argmin(loss)],positive=grid[1+np.argmin(loss[1:])])
    print(cfg)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

def evaluate(ms,tag):
    verify()
    cfg=json.load(open('config.json'))
    w=cfg['joint']['positive']
    rows=[]
    for m in ms:
        U,y,a=load(m)
        models=dict(pivot=U,selected=U+cfg['joint']['best']*a[0,:,:,0],
                    initial=U+w*a[0,:,:,1],only=cfg['only']['positive']*a[0,:,:,0])
        for i,k in enumerate(['joint','fixed','direct','mirror']):
            models[k]=U+w*a[i,:,:,0]
        for k,z in models.items():
            for j,(l,t) in enumerate(zip(logp(z),y)):
                q=np.exp(l)
                choice=q.argmax() if sum(q==q.max())==1 else -1
                rows.append(dict(region=m,group=j,station=t,method=k,choice=choice,
                                 hit=int(choice==t),loss=-l[t],brier=1-2*q[t]+q@q,confidence=q.max()))
    with open(tag+'.csv','w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
if __name__=='__main__':
    if sys.argv[1:]==['train']:train()
    else:
        evaluate([1,3,5,7],'simulation')
        evaluate([15,16,17],'apollo')
