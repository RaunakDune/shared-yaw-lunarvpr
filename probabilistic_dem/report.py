"""Synthetic temperatures, then frozen comparison at station level."""
from pathlib import Path
import hashlib,json,sys,numpy as np
models=['visibility','fixed','rerendered']
def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def load(tag,key='values'):
    z=np.load(tag+'.npz')[key].astype(float)
    z=np.logaddexp.reduce(z,axis=1)-np.log(3)
    z=np.logaddexp.reduce(z+np.log([.5,.125,.125,.125,.125])[None,None,:,None],axis=2)
    gp=np.logaddexp(z[:,:,2],z[:,:,3])-np.log(2)
    return np.concatenate([z[:,:,:2],gp[:,:,None],z[:,:,2:]],axis=2)

def fit(x,y):
    x=x-x.max(1,keepdims=True)
    lo,hi=.001,10.
    for _ in range(55):
        beta=(lo+hi)/2
        p=np.exp(x*beta)
        grad=((x*p).sum(1)/p.sum(1)-x[np.arange(len(y)),y]).sum()
        if grad>0:hi=beta
        else:lo=beta
    return 2/(lo+hi)

def pred(x):
    return np.where((x==x.max(1,keepdims=True)).sum(1)==1,x.argmax(1),-1)

def per(x,y,temp):
    z=x/temp
    lp=z-np.logaddexp.reduce(z,axis=1)[:,None]
    p=np.exp(lp)
    idx=np.arange(len(y))
    same=x==x.max(1,keepdims=True)
    return np.c_[pred(x)==y,-lp[idx,y],(p*p).sum(1)-2*p[idx,y]+1,p.max(1),same[idx,y]/same.sum(1)]

def stats(m):
    hit,nll,brier,c,f=m.T
    bins=np.minimum((c*10).astype(int),9)
    ece=np.abs(np.bincount(bins,weights=c-f)).sum()/len(hit)
    return [int(hit.sum()),*np.round([nll.mean(),brier.mean(),ece,c.mean()],5).tolist(),int(hit[c>.9].sum()),int((c>.9).sum())]
def show(tag,a):
    print(tag,a.shape[1],'hits, NLL, Brier, ECE, mean confidence, correct/accepted >.9')
    for k,row in zip(models,a):print(k,stats(row))
def validate(tag):
    d=np.load('scores_'+tag+'.npz')
    ranges=d['ranges']
    print(tag,'median range km, median separation at 1.5 deg, boundary fraction',
          np.round([np.median(ranges)/1000,np.median(np.sqrt((ranges-np.roll(ranges,15,1))**2+
          2*ranges*np.roll(ranges,15,1)*(1-np.cos(np.deg2rad(1.5))))),np.mean(ranges>=(31920 if tag.startswith('block') else 44920))],4),
          'changes any, 250m, 1km, mean angle shift',np.round(d['stats'].mean((0,1)),5))
    assert np.isfinite(d['values']).all()
    return load('scores_'+tag)
def synthetic():
    x=np.stack([validate('block'+str(i)) for i in range(8)])
    y=np.repeat(np.arange(12),6)
    temps={}
    for label,idx in [('broad',[0,2,4,6]),('short',[4,6]),('balanced_half',[0,2,4,6])]:
        v=x[idx].reshape(-1,12,5)
        targets=np.tile(y,len(idx))
        if label=='balanced_half':
            # Instead of changing occlusion proportions, retain alternate whole sites.
            keep=(targets%2)==0
            v,targets=v[keep],targets[keep]
        temps[label]=[fit(v[:,:,k],targets) for k in range(3)]
    if 'fit' in sys.argv:
        assert not Path('freeze.sha256').exists()
        Path('temperature.json').write_bytes((json.dumps(temps,indent=2)+'\n').encode())
    saved=json.loads(Path('temperature.json').read_text())
    for name in saved:assert np.allclose(temps[name],saved[name])
    print('calibration',saved)
    test=x[1::2].reshape(-1,12,5)
    for name in saved:
        a=np.stack([per(test[:,:,k],np.tile(y,4),t) for k,t in enumerate(saved[name])])
        show('held out '+name,a)
        if name=='broad':
            print('block hits',a[:,:,0].reshape(3,4,72).sum(2))
            print('clean/occluded hits',a[:,:,0].reshape(3,-1,2).sum(1))
    return saved
def photos(temps):
    rng=np.random.default_rng(23122026)
    boot=np.zeros((20000,7))
    pooled={name:[] for name in temps}
    diag=[]
    for m in (15,16,17):
        d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
        y=np.array([list(sites).index(t) for t in d['station']])
        tag='photo'+str(m)
        x=validate(tag)
        old=load('../terrain_covariance/apollo'+str(m))
        print('visibility baseline agreement',sum(pred(x[:,:,0])==pred(old[:,:,0])))
        for name in temps:
            rows=np.stack([per(x[:,:,k],y,t) for k,t in enumerate(temps[name])])
            pooled[name].append(rows)
        a=pooled['broad'][-1]
        show(m,a)
        v=np.c_[np.ones(len(y)),(a[2]-a[0])[:,:3],(a[2]-a[1])[:,:3]]
        groups=np.stack([v[y==i].sum(0) for i in range(len(sites))])
        boot+=groups[rng.integers(len(groups),size=(len(boot),len(groups)))].sum(1)
        print('gains losses vs visibility and fixed',[(int(sum(v[:,i]>0)),int(sum(v[:,i]<0))) for i in [1,4]])
        diag.append(np.c_[pred(x[:,:,2])==pred(load('scores_'+tag,'coarse')[:,:,2]),pred(x[:,:,3])==pred(x[:,:,4])])
    for label,rows in pooled.items():show('pooled '+label,np.concatenate(rows,axis=1))
    print('dense/coarse and halves agreement',np.concatenate(diag).sum(0))
    print('95% station intervals for hit/NLL/Brier changes vs baseline then fixed')
    print(np.percentile(boot[:,1:]/boot[:,0:1],[2.5,97.5],axis=0))

if __name__=='__main__':
    if 'fit' not in sys.argv:verify()
    t=synthetic()
    if 'fit' not in sys.argv:photos(t)
