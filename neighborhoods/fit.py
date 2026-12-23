"""Distance-conditioned logit corrections. Run in neighborhoods/ with NumPy."""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('../discriminate').resolve()))
from experiment import pooled,logp,distance
train=[0,1,3,5,7,9]
test=[2,4,6,8,10,11]
def load(m):
    if m<12:
        b=np.load(f'block{m}.npz')
        x=b['xy']
        return b['U'].astype(float),b['y'],b['S'].astype(float),np.linalg.norm(x[:,None]-x,axis=2)
    a=np.load(f'../inverse/prior{m}.npz')
    return a['U'],a['y'],np.load(f'../discriminate/sample{m}.npz')['S'][:,:,1].astype(float),distance(m)*1000

def features(S):
    # Joint orientation, Sun and reflectance grid. Preserve reflected control channels.
    mean=pooled(S,0)
    mid=pooled(S,16)
    sharp=pooled(S,64)
    return np.concatenate([10*mean,20*(mid-mean),20*(sharp-mid)],axis=2)

def pairs(F,D,conditioned=True):
    bands=[(0,175),(175,450),(450,1200)] if conditioned else [(0,1200)]
    delta=F[:,:,None,:]-F[:,None,:,:]
    return np.concatenate([delta*((D>lo)&(D<=hi))[None,:,:,None] for lo,hi in bands],3)

def design(U,y,S,D,conditioned):
    P=pairs(features(S),D,conditioned)
    i,j=np.where((D[y]>0)&(D[y]<=1200))
    X=P[i,y[i],j]
    u=U[i,y[i]]-U[i,j]
    # Equal loss per distance stratum. Favor strong wrong stations inside each.
    binid=np.digitize(D[y[i],j],[175,450],right=True)
    w=np.exp(-np.maximum(u,0)/2)+.1
    for k in np.unique(binid):w[binid==k]/=w[binid==k].sum()
    return X,u,w/w.sum()

def solve(data,lam):
    X,u,w=[np.concatenate(a) for a in zip(*data)]
    w/=w.sum()
    theta=np.zeros(X.shape[1])
    def loss(a):return w@np.logaddexp(0,-(u+X@a))+.5*lam*(a@a)
    for _ in range(40):
        q=1/(1+np.exp(np.clip(u+X@theta,-80,80)))
        grad=lam*theta-X.T@(w*q)
        H=(X.T*(w*q*(1-q)))@X+lam*np.eye(len(theta))
        step=np.linalg.solve(H,grad)
        if np.linalg.norm(step)<1e-8:break
        rate=1.
        while rate>1e-9 and loss(theta-rate*step)>loss(theta):rate*=.5
        theta-=rate*step
    return theta

def predict(U,S,D,theta,conditioned=True):
    delta=pairs(features(S),D,conditioned)@np.asarray(theta)
    # Weighted least squares projection of the antisymmetric pair corrections.
    p=np.exp(logp(U))
    return U+(delta*p[:,None,:]).sum(2)

def loss(z,y):return float(-logp(z)[np.arange(len(y)),y].mean())
def calibrate():
    assert not Path('freeze.sha256').exists()
    blocks=[load(m) for m in train]
    scales=[1,2,4,8,12,16,24,32,48,64,96,128]
    def temperature(ids):
        return min(scales,key=lambda b:np.mean([loss(b*blocks[j][0],blocks[j][1]) for j in ids]))
    ids=list(range(len(blocks)))
    cfg=dict(beta=temperature(ids))
    for label,cond in [('distance',True),('shared',False)]:
        cv={}
        for lam in [.003,.03,.3,3.]:
            values=[]
            for hold in ids:
                use=[j for j in ids if j!=hold]
                beta=temperature(use)
                X=[design(beta*blocks[j][0],*blocks[j][1:],cond) for j in use]
                theta=solve(X,lam)
                U,y,S,D=blocks[hold]
                values.append(loss(predict(beta*U,S,D,theta,cond),y))
            cv[lam]=values
        best=min(cv,key=lambda k:np.mean(cv[k]))
        final=solve([design(cfg['beta']*U,y,S,D,cond) for U,y,S,D in blocks],best)
        cfg[label]=dict(cv=cv,penalty=best,theta=final.tolist())
        print(label,'CV',[(k,round(np.mean(v),5)) for k,v in cv.items()],'params',final.round(3))
    print('sky scale',cfg['beta'])
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

def score(ms,tag):
    verify()
    cfg=json.load(open('config.json'))
    rows=[];archive={}
    for m in ms:
        U,y,S,D=load(m)
        assert np.isfinite(S).all() and np.all(S.reshape(len(y),-1).std(1)>1e-6)
        if m<12:U=cfg['beta']*U
        theta=cfg['distance']['theta']
        models=dict(base=U,distance=predict(U,S,D,theta),
            shared=predict(U,S,D,cfg['shared']['theta'],False),
            mirror=predict(U,S[...,::-1],D,theta),
            reversed=predict(U,S,D,np.asarray(theta).reshape(3,-1)[::-1].ravel()))
        for name,z in models.items():
            archive[name+str(m)]=z
            for j,(l,t) in enumerate(zip(logp(z),y)):
                p=np.exp(l)
                choice=p.argmax() if sum(l==l.max())==1 else -1
                rows.append(dict(region=m,group=j,station=t,model=name,choice=choice,hit=int(choice==t),
                    loss=-l[t],brier=1-2*p[t]+p@p,confidence=p.max(),
                    error_m=D[t,choice] if choice>=0 else np.nan))
    np.savez_compressed(tag+'.npz',**archive)
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    if sys.argv[1:]==['train']:calibrate()
    else:
        score(test,'test')
        score([15,16,17],'apollo')
