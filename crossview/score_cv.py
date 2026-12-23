"""Freeze calibration, then evaluate two reciprocal splits without refitting."""
from pathlib import Path
import numpy as np
import csv,sys,json,hashlib
train=[0,1,3,5,7,9]
test=[2,4,6,8,10,11]
grid=[0,.25,.5,1,2,4,8,16,32,64]
temp=24.
def evidence(x):
    return (np.logaddexp.reduce(temp*x,axis=-1)-np.log(16))/temp

def load(m,kind):
    if m<12:
        scene=np.load(f'../neighborhoods/block{m}.npz')
        U=scene['U'].astype(float)*16
    else:
        scene=np.load(f'../inverse/prior{m}.npz')
        U=scene['U']
    y=scene['y']
    d=np.load(f'{kind}{m}.npz')
    a=d['records'].astype(float)
    assert a.shape==(*U.shape,4,3,34) and np.isfinite(a).all()
    for i,fold in enumerate(d['folds']):
        assert sorted(np.r_[fold,d['folds'][i^1]])==list(range(8))
    pos=a[...,:2]
    A=a[...,2:18]
    B=a[...,18:34]
    # Conditional evidence of unseen images with the same solar direction.
    fit=evidence(A)
    pred=evidence(A+B)-fit
    np.testing.assert_allclose(B[:,:,::2,0],A[:,:,1::2,0],atol=1e-5)
    np.testing.assert_allclose(B[:,:,1::2,0],A[:,:,::2,0],atol=1e-5)
    assert np.all(abs(pos)<=16) and np.all(pos[:,:,:,0]==0)
    assert np.allclose(pos[:,:,:,1]%7,0)
    obj=fit-.025*((pos/15)**2).sum(-1)
    assert np.diff(obj,axis=-1).min()>-2e-6
    return U,y,fit,pred,pos

def logp(z):
    x=z-z.max(1,keepdims=True)
    return x-np.log(np.exp(x).sum(1,keepdims=True))
def train_weights():
    assert not Path('freeze.sha256').exists()
    cfg={}
    for kind in ['fits','cond']:
        U,y,_,p,_=[np.concatenate(x) for x in zip(*(load(m,kind) for m in train))]
        for name,k in [('fixed',0),('continuous',2),('only',2)]:
            a=p[:,:,:,k].mean(2)
            losses=[float(-logp((0 if name=='only' else U)+w*a)[np.arange(len(y)),y].mean()) for w in grid]
            cfg[kind+'_'+name]=dict(grid=grid,loss=losses,best=grid[np.argmin(losses)],positive=grid[1+np.argmin(losses[1:])])
            print(kind,name,np.round(losses,4))
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

def evaluate(ms,tag):
    verify()
    cfg=json.load(open('config.json'))
    rows=[]
    for m in ms:
        for kind in ['fits','cond']:
            U,y,fit,pred,pos=load(m,kind)
            c=cfg[kind+'_continuous']
            w=c['positive']
            p=pred.mean(2)
            z=dict(base=U,selected=U+c['best']*p[:,:,2],fixed=U+w*p[:,:,0],grid=U+w*p[:,:,1],
                continuous=U+w*p[:,:,2],fixed_tuned=U+cfg[kind+'_fixed']['best']*p[:,:,0],
                insample=U+w*fit[:,:,:,2].mean(2),
                interleaved=U+w*pred[:,:,:2,2].mean(2),halves=U+w*pred[:,:,2:,2].mean(2))
            for i,name in enumerate(['center_only','grid_only','continuous_only']):
                z[name]=cfg[kind+'_only']['positive']*p[:,:,i]
            for method,v in z.items():
                for j,(t,l) in enumerate(zip(y,logp(v))):
                    q=np.exp(l)
                    k=q.argmax() if sum(q==q.max())==1 else -1
                    rows.append(dict(region=m,group=j,station=t,poses=kind,method=method,choice=k,hit=int(k==t),
                                     loss=-l[t],brier=1-2*q[t]+q@q,confidence=q.max()))
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    if sys.argv[1:]==['train']:train_weights()
    else:
        evaluate(test,'simulation')
        evaluate([15,16,17],'apollo')
