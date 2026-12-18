"""Train positive station evidence weights on the even simulation blocks."""
from pathlib import Path
import csv,sys,hashlib,json
import numpy as np
sys.path.insert(0,'../dense')
from evaluate import score,show,paired

lock=Path('freeze.sha256')
arms={'sky':[0],'boundary':[0,1],'fold':[0,2],'rim':[0,3],'unoriented':[0,4],
      'terrain':[1,2,3],'ordinary':[0,1,2,3],'full':[0,1,2,3]}
def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def groups(m):
    if m<8:return np.arange(144).reshape(12,12),np.arange(12)
    folder=Path('../TerrainPose' if m==15 else f'../apollo{m}')
    labels=np.load(folder/('labels.npz' if m==15 else 'validation.npz'))
    names=list(np.load(folder/'maps.npz')['station'])
    ids=[np.flatnonzero(labels['pan']==k) for k in np.unique(labels['pan'])]
    assert all(len(set(labels['station'][i]))==1 for i in ids)
    return ids,np.array([names.index(labels['station'][i[0]]) for i in ids])

def data(m):
    with np.load(f'scene{m}.npz') as d:
        names=d['names'].tolist()
        if m<8:
            sun=d['sun']
            assert np.allclose(sun[:,:,1],[8,8,28,28])
            assert np.allclose((sun[:,1::2,0]-sun[:,::2,0])%360,180)
        else:assert str(d['pixels'])==str(np.load(f'../spectral/links{m}.npz')['pixels'])
        vis=d['vis']
        f=d['feature'].astype(float)
        sky=np.repeat(d['pose'][...,0,None,None],2,axis=3)
        x=np.concatenate([sky,f],-1)
    x-=x.mean(2,keepdims=True)
    x[vis<.1]=0
    assert np.isfinite(x).all()
    ids,y=groups(m)
    assert sum(map(len,ids))==x.shape[1]
    # condition, panorama, station, original/reflected, cue
    out=np.stack([x[:,i].sum(1)/np.sqrt(len(i)) for i in ids],1)
    return names,out,y

def train(x,y,channels,penalty):
    # x: four lighting conditions, panorama, station, cue.
    # Penalize variation of the candidate logits under paired relighting.
    v=(x-x.mean(0,keepdims=True)).reshape(-1,x.shape[-1])
    H=.015*np.eye(x.shape[-1])+penalty*(v.T@v)/len(v)
    X=x.reshape(-1,*x.shape[2:])
    Y=np.tile(y,len(x))
    target=X[np.arange(len(Y)),Y].mean(0)
    w=np.zeros(x.shape[-1])
    for _ in range(120):
        prev=w.copy()
        for j in channels:
            w[j]=0
            base=X@w
            a=X[:,:,j]
            lo,hi=0.,12.
            for _ in range(34):
                t=(lo+hi)/2
                z=base+t*a
                p=np.exp(z-z.max(1,keepdims=True))
                g=((p*a).sum(1)/p.sum(1)).mean()-target[j]+H[j]@w+H[j,j]*t
                if g>0:hi=t
                else:lo=t
            w[j]=(lo+hi)/2
            if w[j]<1e-8:w[j]=0
        if np.max(abs(prev-w))<1e-7:break
    return w

def fit():
    assert not lock.exists()
    inputs=[data(m) for m in [0,2,4,6]]
    x=np.concatenate([v[:,:,:,0,:] for _,v,y in inputs],axis=1)
    y=np.concatenate([y for _,v,y in inputs])
    scale=np.maximum(1e-6,np.sqrt(np.mean(x*x,axis=(0,1,2))))
    x=np.clip(x/scale,-5,5)
    settings={}
    for k,chs in arms.items():
        penalty=0. if k=='ordinary' else .1
        w=train(x,y,chs,penalty)
        settings[k]=w.tolist()
        print(k,w,score((x@w).reshape(-1,12),np.tile(y,4))[:,1].mean())
    cfg=dict(scale=scale.tolist(),models=settings)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def predict(x,cfg):
    u=np.clip(x/np.array(cfg['scale']),-5,5)
    z={k:u[:,:,:,0,:]@w for k,w in cfg['models'].items()}
    z['mirror']=u[:,:,:,1,:]@cfg['models']['full']
    return z

def evaluate(real):
    verify()
    tag='apollo' if real else 'simulation'
    cfg=json.load(open('config.json'))
    allrows=[];archive={};dataset={}
    for m in ([15,16,17] if real else [1,3,5,7]):
        names,x,y=data(m)
        z=predict(x,cfg)
        archive[str(m)+'_truth']=y
        for k,v in z.items():archive[str(m)+'_'+k]=v
        for c,name in enumerate(names):
            a={k:score(v[c],y) for k,v in z.items()}
            dataset.setdefault(name,[]).append((a,y))
            print(tag,m,name,{k:int(v[:,0].sum()) for k,v in a.items()})
            for j,label in enumerate(y):
                row=dict(region=m,condition=name,group=j,station=label)
                for k,v in z.items():
                    u=v[c,j]
                    row[k]=int(u.argmax()) if sum(u==u.max())==1 else -1
                    row[k+'_confidence']=a[k][j,3]
                allrows.append(row)
    np.savez_compressed(tag+'.npz',**archive)
    with open(tag+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(allrows)
    for name,rows in dataset.items():
        show(name,{k:np.concatenate([a[k] for a,y in rows]) for k in z})
        for k in ['sky','ordinary','mirror']:paired(rows,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:fit()
    else:
        for real in [False,True]:
            if not sys.argv[1:] or ('apollo' if real else 'simulation') in sys.argv[1:]:evaluate(real)
