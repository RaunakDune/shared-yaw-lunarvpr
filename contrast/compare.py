"""Calibration and replay using archived similarities. NumPy only."""
import numpy as np,sys,csv,json,hashlib
from pathlib import Path
train=[0,2,4,6]
test=[1,3,5,7]
missions=[15,16,17]
names=['dino','mean','netvlad','plain','terrain']
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
def inputs(m):
    P=np.load(f'../marginal/input{m}.npz')['P'].astype(float)
    F=np.load(f'sim{m}.npz')
    if m<8:groups=np.arange(144).reshape(12,12);y=np.arange(12)
    else:
        lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[]
        for j in np.unique(lab['pan']):
            x=np.where(lab['pan']==j)[0]
            groups.append(x[np.argsort(lab['frame'][x])])
        y=np.load(f'../inverse/prior{m}.npz')['y']
    assert sorted(np.concatenate(groups))==list(range(len(P)))
    return P,{name:F[name].astype(float) for name in names},groups,y

def cues(P,F,std):
    sky=P[...,0]
    sky=sky-sky.max((1,2),keepdims=True)
    # Integrate over three fitted skyline modes and two illumination samples per heading.
    def kernel(phase):
        d=(np.arange(24)*15-P[...,1,None]+phase+180)%360-180
        K=np.exp(-.5*(d/12)**2)
        return K/K.sum(-1,keepdims=True)
    K=kernel(0)
    rev=kernel(180)
    valid=P[...,0].max((1,2))>0
    for b in [.25,.5,1.,2.]:
        yield 'sky',(0,b),np.log(np.exp(b*sky).mean(2))
    for name in names:
        x=F[name]/std[name]
        x=x-x.max((1,2,3),keepdims=True)
        for a in [.5,1.,2.,4.,8.]:
            visual=np.exp(a*x).mean(-1)
            raw=np.log(visual.mean(-1).clip(1e-250))
            yield name,(a,0),raw
            aligned=(visual[:,:,None]*K).sum(-1)
            rotated=(visual[:,:,None]*rev).sum(-1)
            for b in [.25,.5,1.,2.]:
                weight=np.exp(b*sky)
                def joint(v):
                    return np.where(valid[:,None],np.log((v*weight).mean(2).clip(1e-250)),raw)
                yield name+'_shared',(a,b),joint(aligned)
                yield name+'_free',(a,b),raw+np.log(weight.mean(2).clip(1e-250))
                if name=='terrain':yield name+'_rotated',(a,b),joint(rotated)

def pool(x,groups):
    return np.stack([x[g].sum(0)/np.sqrt(len(g)) for g in groups])

def logp(x):
    v=x-x.max(-1,keepdims=True)
    return v-np.log(np.exp(v).sum(-1,keepdims=True))

def fit():
    data=[inputs(m) for m in train]
    std={name:float(np.mean([F[name].std((1,2,3)).mean() for P,F,g,y in data])) for name in names}
    losses={}
    for P,F,g,y in data:
        for name,(a,b),x in cues(P,F,std):
            z=pool(x,g)
            for t in [.125,.25,.5,1.,2.,4.]:
                loss=-logp(t*z)[np.arange(len(y)),y].mean()
                losses.setdefault(name,{}).setdefault((a,b,t),[]).append(loss)
    best={key:min(grid,key=lambda h:np.mean(grid[h])) for key,grid in losses.items()}
    # Fixed-weight controls alongside independently tuned baselines.
    for mode in ['free','rotated']:best['terrain_'+mode+'_same']=best['terrain_shared']
    return dict(std=std,best=best)

def evaluate(cfg):
    rows=[];frames=[];summary=[]
    for m in test+missions:
        P,F,g,y=inputs(m)
        for name,ab,x in cues(P,F,cfg['std']):
            for key,(a,b,t) in cfg['best'].items():
                if key.removesuffix('_same')!=name or (a,b)!=ab:continue
                for target,Z,Y in [(rows,pool(x,g),y),(frames,x,np.empty(len(x),int))]:
                    if target is frames:
                        for ids,s in zip(g,y):Y[ids]=s
                    z=logp(Z*t)
                    pred=z.argmax(1)
                    pred[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
                    for j,s in enumerate(Y):
                        target.append(dict(region=m,method=key,index=j,truth=s,pred=pred[j],
                            hit=int(pred[j]==s),bits=-z[j,s]/np.log(2),confidence=np.exp(z[j].max()),
                            brier=((np.exp(z[j])-np.eye(len(z[j]))[s])**2).sum()))
    save('panoramas',rows)
    save('frames',frames)
    for key in cfg['best']:
        for regions in [test,[15],[16],[17],missions]:
            rs=[r for r in rows if r['method']==key and r['region'] in regions]
            fs=[r for r in frames if r['method']==key and r['region'] in regions]
            summary.append(dict(method=key,regions='-'.join(map(str,regions)),n=len(rs),
                hits=sum(r['hit'] for r in rs),frames=sum(r['hit'] for r in fs),
                **{k:np.mean([r[k] for r in rs]) for k in ['bits','confidence','brier']}))
    save('summary',summary)

if __name__=='__main__':
    if sys.argv[1]=='fit':
        cfg=fit()
        Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
        print(cfg)
    else:
        for line in Path('freeze.sha256').read_text().splitlines():
            h,f=line.split('  ')
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
        evaluate(json.load(open('config.json')))
