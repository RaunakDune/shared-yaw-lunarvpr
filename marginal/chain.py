"""Sum over pose paths with a shared station and masked visual rotation factors."""
from bundle_mask import *
import hashlib,csv,itertools

lock=Path('freeze.sha256')
def verify():
    for line in lock.read_text().splitlines():
        h,k=line.split()
        if hashlib.sha256(Path(k).read_bytes()).hexdigest()!=h:raise ValueError(k)

def read(m):
    d=np.load(f'input{m}.npz')
    if m<8:groups=np.arange(144).reshape(12,12)
    else:
        lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[]
        for i in np.unique(lab['pan']):
            ix=np.flatnonzero(lab['pan']==i)
            groups.append(ix[np.argsort(lab['frame'][ix])])
    y=p.labels(m,groups)
    ref=np.load(f'../semantic/scene{m}.npz')
    k=int(d['k'])
    np.testing.assert_allclose(d['P'][:,:,0],ref['pose'][k],atol=.001)
    np.testing.assert_allclose(d['B'][:,:,0,0],ref['feature'][k,:,:,0,0],atol=1e-5)
    return d,groups,y

def prepare(d,groups):
    P=d['P'].astype(float)
    R=opt.rotations(P[...,1:])
    ok=d['edge'][:,:,1].mean(1)>=.1
    B=d['B'].astype(float)
    L=d['L']
    result=[]
    for ids in groups:
        links=opt.edges(ids,L,ok[ids])
        cost=opt.relations(R[ids],links)
        a=2-2*np.cos(np.deg2rad(10))
        C=np.zeros((len(ids)-1,P.shape[1],3,3))
        for j,v in cost.items():C[j]=v/(v+a)
        result.append((P[ids,:,:,0],B[ids],C,len(links)))
    return result

def integrate(u,c,hard=False):
    # Uniform proposal mass per state. State-count constants cancel by station.
    reduce=np.max if hard else np.logaddexp.reduce
    v=u[0]
    for j in range(len(c)):
        v=u[j+1]+reduce(v[:,:,None]-c[j],axis=1)
    return reduce(v,axis=1)

def predict(inputs,h,mode='full'):
    beta,lam,weight=h
    if mode=='independent':lam=0
    if mode=='sky':weight=0
    result=[]
    for S,B,C,_ in inputs:
        u=S+weight*B[...,int(mode=='mirror')]
        v=integrate(beta*u,beta*lam*C,mode=='map')/np.sqrt(len(S))
        result.append(v-v.mean())
    return np.stack(result)

def fit():
    assert not lock.exists()
    sets=[]
    for m in (0,2,4,6):
        d,ids,y=read(m)
        sets.append((prepare(d,ids),y))
    grid=list(itertools.product([.25,.5,1.,2.],[0.,2.,6.],[0.,4.,16.,48.]))
    losses=[np.mean([e.score(predict(x,h),y)[:,1].mean() for x,y in sets]) for h in grid]
    best=lambda cond:grid[min((i for i,h in enumerate(grid) if cond(h)),key=losses.__getitem__)]
    cfg=dict(grid=grid,loss=losses,full=best(lambda h:h[1]*h[2]>0),free=best(lambda h:True),
             sky=best(lambda h:h[2]==0),independent=best(lambda h:h[1]==0))
    for k in ['full','free','sky','independent']:print(k,cfg[k],losses[grid.index(cfg[k])])
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def evaluate(real):
    verify()
    cfg=json.load(open('config.json'))
    tag='apollo' if real else 'simulation'
    rows=[];data=[];archive={}
    for m in ([15,16,17] if real else [1,3,5,7]):
        d,groups,y=read(m)
        inputs=prepare(d,groups)
        z={k:predict(inputs,cfg.get(k,cfg['full']),k) for k in ['full','sky','independent','map','mirror','free']}
        extra={}
        if real:
            other,extra=bundle(m,d,groups,y)
            z.update(other)
        a={k:e.score(v,y) for k,v in z.items()}
        print(m,'rotations',sum(v[3] for v in inputs),{k:int(v[:,0].sum()) for k,v in a.items()},flush=True)
        for k,v in dict(z,**extra,truth=y).items():archive[str(m)+'_'+k]=v
        for j,t in enumerate(y):
            row=dict(region=m,group=j,station=t,rotations=inputs[j][3])
            for k,v in z.items():
                row[k]=int(v[j].argmax()) if sum(v[j]==v[j].max())==1 else -1
                row[k+'_confidence']=a[k][j,3]
            rows.append(row)
        data.append((a,y))
    np.savez_compressed(tag+'.npz',**archive)
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    e.show(tag,{k:np.concatenate([a[k] for a,y in data]) for k in z})
    for k in z:
        if k!='full':e.paired(data,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:fit()
    else:
        for real in [False,True]:
            if not sys.argv[1:] or ('apollo' if real else 'simulation') in sys.argv[1:]:evaluate(real)
