"""Synthetic temperatures, then frozen comparison at station level."""
from pathlib import Path
import hashlib,json,sys,numpy as np
train=['Imbrium','far_n','north']
test=['Tranquillitatis','far_s','south']
models=['visibility','independent','terrain']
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
def data(regions):
    return np.concatenate([load(name) for name in regions]),np.tile(np.r_[np.repeat(np.arange(12),12),np.repeat(np.arange(12),4)],len(regions))
def calibrate():
    x,y=data(train)
    temps=[fit(x[:,:,i],y) for i in range(3)]
    print('temperatures',temps)
    if 'fit' in sys.argv:
        assert not Path('freeze.sha256').exists()
        Path('temperature.json').write_bytes((json.dumps(temps,indent=2)+'\n').encode())
    assert np.allclose(temps,json.loads(Path('temperature.json').read_text()))
    x,y=data(test)
    a=np.stack([per(x[:,:,i],y,t) for i,t in enumerate(temps)])
    show('Held out',a)
    idx=np.arange(len(y))%192
    for j,name in enumerate(['clean','foreground','smooth','both','DEM','DEM+foreground']):
        subset=(idx<144)&(idx%4==j) if j<4 else (idx>=144)&(idx%2==j-4)
        print(name,subset.sum(),a[:,subset,0].sum(1),a[:,subset,1].mean(1))
    return temps

def photos(temps):
    rng=np.random.default_rng(20122027)
    rows=[]
    boot=np.zeros((20000,7))
    diagnostic=[]
    for m in (15,16,17):
        d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
        y=np.array([list(sites).index(t) for t in d['station']])
        tag='apollo'+str(m)
        x=load(tag)
        low=load(tag,'coarse')
        old=np.load('../correlated/'+tag+'.npz')['values'][...,2].astype(float)
        old=np.logaddexp.reduce(np.logaddexp.reduce(old,axis=1)+np.log([.5,.125,.125,.125,.125]),axis=2)
        print('baseline replicated',np.sum(pred(x[:,:,0])==pred(old)),'of',len(y))
        a=np.stack([per(x[:,:,i],y,t) for i,t in enumerate(temps)])
        rows.append(a)
        show(m,a)
        delta=a[2]-a[0]
        print('gains losses',int(sum(delta[:,0]>0)),int(sum(delta[:,0]<0)))
        diff=np.c_[np.ones(len(y)),delta[:,:3],(a[2]-a[1])[:,:3]]
        groups=np.stack([diff[y==j].sum(0) for j in range(len(sites))])
        print('station changes',groups[:,1])
        boot+=groups[rng.integers(len(sites),size=(len(boot),len(sites)))].sum(1)
        diagnostic.append(np.c_[pred(x[:,:,2])==pred(low[:,:,2]),pred(x[:,:,3])==pred(x[:,:,4])])
    show('pooled',np.concatenate(rows,axis=1))
    print('dense vs coarse and field halves agreement',np.concatenate(diagnostic).sum(0))
    print('95% station intervals, hit/NLL/Brier changes vs visibility, then independent')
    print(np.percentile(boot[:,1:]/boot[:,0:1],[2.5,97.5],axis=0))

if __name__=='__main__':
    if 'fit' not in sys.argv:verify()
    t=calibrate()
    if 'fit' not in sys.argv:photos(t)
