"""NumPy evaluation. Fit temperatures on three synthetic regions only."""
from pathlib import Path
import numpy as np,sys,json,itertools,hashlib
train=['Imbrium','far_n','north']
test=['Tranquillitatis','far_s','south']
models=['independent','AR','visibility','joint']

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def load(name,key='values'):
    z=np.load(name+'.npz')[key].astype(float)
    z=np.logaddexp.reduce(z,axis=1)-np.log(3)
    return np.logaddexp.reduce(z+np.log([.5,.125,.125,.125,.125])[None,None,:,None],axis=2)

def data(regions):
    return np.concatenate([load(name) for name in regions]),np.tile(np.repeat(np.arange(12),12),len(regions))

def fit(x,y):
    a,b=.001,10.
    x=x-x.max(1,keepdims=True)
    for _ in range(60):
        m=(a+b)/2
        z=np.exp(x*m)
        g=((x*z).sum(1)/z.sum(1)-x[np.arange(len(y)),y]).sum()
        if g>0:b=m
        else:a=m
    return 2/(a+b)

def pred(x):
    return np.where((x==x.max(1,keepdims=True)).sum(1)==1,x.argmax(1),-1)

def per(x,y,temp):
    z=x/temp
    lp=z-np.logaddexp.reduce(z,axis=1)[:,None]
    p=np.exp(lp)
    idx=np.arange(len(y))
    correct=pred(x)==y
    same=x==x.max(1,keepdims=True)
    frac=same[idx,y]/same.sum(1)
    return np.c_[correct,-lp[idx,y],(p*p).sum(1)-2*p[idx,y]+1,p.max(1),frac]

def summary(m):
    ok,nll,br,c,f=m.T
    bins=np.minimum((c*10).astype(int),9)
    ece=np.abs(np.bincount(bins,weights=c-f)).sum()/len(ok)
    return [int(ok.sum()),*np.round([nll.mean(),br.mean(),ece,c.mean()],5).tolist(),int(ok[c>.9].sum()),int((c>.9).sum())]

def report(title,rows):
    print(title,len(rows[0]),'hits, NLL, Brier, ECE, mean confidence, hits >.9, accepted')
    for name,r in zip(models,rows):print(name,summary(r))

def synthetic():
    x,y=data(train)
    temps=[fit(x[:,:,k],y) for k in range(4)]
    print('temperatures',temps)
    if 'fit' in sys.argv:
        assert not Path('freeze.sha256').exists()
        Path('temperature.json').write_bytes((json.dumps(temps,indent=2)+'\n').encode())
    assert np.allclose(temps,json.loads(Path('temperature.json').read_text()))
    x,y=data(test)
    report('held out',[per(x[:,:,k],y,t) for k,t in enumerate(temps)])
    for i,case in enumerate(['clean','occlusion','smooth','both']):
        print(case,[(pred(s)==y[i::4]).sum().item() for s in np.moveaxis(x[i::4],2,0)])
    return temps

def photo(temps):
    allrows=[]
    previous=[]
    for m in (15,16,17):
        d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
        y=np.array([list(sites).index(t) for t in d['station']])
        x=load('apollo'+str(m))
        old=np.load(f'../uncertainty/apollo{m}.npz')['values'][...,0]
        old=np.logaddexp.reduce(np.logaddexp.reduce(old.astype(float),axis=1)+np.log([.5,.125,.125,.125,.125]),axis=2)
        assert np.array_equal(pred(x[:,:,0]),pred(old))
        previous.append(per(old,y,2.912157510462831))
        rows=np.stack([per(x[:,:,k],y,t) for k,t in enumerate(temps)])
        report(m,rows)
        delta=rows[-1,:,0]-rows[0,:,0]
        station=np.bincount(y,weights=delta)
        signs=np.array(list(itertools.product([-1,1],repeat=len(station))))
        print('gains/losses, station sign p',sum(delta>0),sum(delta<0),(abs(signs@station)>=abs(delta.sum())).mean())
        print('dense vs coarse same',sum(pred(x[:,:,-1])==pred(load('apollo'+str(m),'coarse')[:,:,-1])))
        allrows.append(rows)
    report('pooled',np.concatenate(allrows,axis=1))
    print('original simulation calibration',summary(np.concatenate(previous)))

if __name__=='__main__':
    if 'fit' not in sys.argv:verify()
    temperatures=synthetic()
    if 'fit' not in sys.argv:photo(temperatures)
