"""Simulation-only fit and sequential replay with a sealed frame reader."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
train=['t0','t2','t8','t10']
cal=['t4','t9','t11']
test=['t1','t3','t5','t15','t16','t17','p8','p9','p10','p11']
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def data(name):
    m=int(name[1:])
    path='' if name.startswith('p') else '../orientation/'
    d=np.load(f'{path}feature{m}.npz')
    q=np.load('quality_'+name+'.npz')
    v=d['valid']
    assert np.array_equal(q['valid'],v) and q['pixels']==d['pixels']
    if path:
        expected={Path(f).name:h for h,f in (l.split('  ') for l in Path('../orientation/archive.sha256').read_text().splitlines())}
        assert str(q['sha'])==expected[f'query{m}.npz']
    if m>=15:
        lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[]
        for i in np.unique(lab['pan']):
            g=np.flatnonzero(lab['pan']==i)
            groups.append(g[np.argsort(lab['frame'][g])])
        y=np.load(f'../inverse/prior{m}.npz')['y']
    else:
        groups=np.arange(len(v)).reshape(-1,12)
        y=np.arange(len(groups))%12
    assert len(y)==len(groups) and sorted(np.concatenate(groups))==list(range(len(v)))
    X=np.concatenate([d['P'][...,0:1],d['X'][:,:,:2].reshape(len(v),len(d['P'][0]),4)],2).astype(float)
    X-=X.mean(1,keepdims=True)
    X*=v[:,None,None]
    return [(X[g],q['Q'][g],v[g],int(t),float(d['sun'][g[0],1])) for g,t in zip(groups,y)]
def soft(x):
    v=np.exp(x-x.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)
def gate(q,a):
    return 1/(1+np.exp(-np.clip(q@a,-25,25)))
def learn(samples):
    X,Q,Y=[],[],[]
    for x,q,v,t,e in samples:
        X.extend(x[v]);Q.extend(q[v]);Y.extend([t]*v.sum())
    X=np.array(X);Q=np.array(Q);Y=np.array(Y)
    scale=X.std((0,1)).clip(1e-6)
    mu=Q.mean(0);sd=Q.std(0).clip(1e-6)
    A=X/scale
    B=np.c_[np.ones(len(Q)),((Q-mu)/sd).clip(-3,3)]
    w=np.ones(5)*.25;a=np.r_[1.,np.zeros(4)]
    idx=np.arange(len(Y));n=X.shape[1]
    for _ in range(500):
        p=soft(A@w)
        r=gate(B,a)
        # Responsibility of the visible component for the labelled station.
        rho=r*p[idx,Y]/(r*p[idx,Y]+(1-r)/n)
        p[idx,Y]-=1
        dw=np.einsum('ij,ijk,i->k',p,A,rho)/len(Y)+.03*w
        da=B.T@(r-rho)/len(Y)+.015*a
        w=np.maximum(0,w-.12*dw)
        a-=.12*da
    return dict(w=(w/scale).tolist(),a=a.tolist(),mu=mu.tolist(),sd=sd.tolist())
def view(row,cfg,mode):
    x,q,valid=row
    n=len(x)
    b=np.r_[1.,((q-cfg['mu'])/cfg['sd']).clip(-3,3)]
    r=float(gate(b,np.array(cfg['a']))) if valid else 0.
    z=x@cfg['w']
    if mode=='sky':z=x[:,0]
    if mode!='mix':r=float(valid)
    p=r*soft(z)+(1-r)/n
    return np.log(p*n+1e-15),np.r_[float(valid),r,q,p.max(),np.ptp(p)]
def predictors(n,chosen,qualities):
    left=np.array([i for i in range(n) if i not in chosen])
    delta=np.abs(left[:,None]-chosen)/n
    d=np.minimum(delta,1-delta)
    u=d.min(1)
    W=np.exp(-.5*(d/.15)**2)
    h=W@qualities/(W.sum(1,keepdims=True)+1e-8)
    return left,np.c_[np.ones(len(u)),u,u**2,h,h*u[:,None]],u
def forecast(samples,cfg):
    rng=np.random.default_rng(284)
    A=[];B=[]
    for x,q,v,y,e in samples:
        rows=[view(r,cfg,'mix') for r in zip(x,q,v)]
        for j in range(2,6):
            chosen=[0,1]+rng.choice(np.arange(2,len(v)),j-2,replace=False).tolist()
            left,H,_=predictors(len(v),chosen,np.array([rows[k][1] for k in chosen]))
            A.extend(H)
            B.extend([[float(v[k]),float(v[k] and rows[k][0].argmax()==y)] for k in left])
    A=np.array(A)
    return np.linalg.solve(A.T@A+.3*np.eye(A.shape[1]),A.T@B).tolist()
def propose(n,chosen,qualities,p,cfg,mode):
    left,H,u=predictors(n,chosen,np.array(qualities))
    if mode=='space':return int(left[u.argmax()])
    # Symmetric noisy vote plus a station-independent erasure event.
    vis,hit=(H@cfg['forecast']).T
    vis=vis.clip(.05,.99)
    K=len(p)
    right=(hit/vis).clip(1/K+.001,.95)
    wrong=(1-right)/(K-1)
    marginal=wrong[:,None]+(right-wrong)[:,None]*p
    mi=-(marginal*np.log(marginal)).sum(1)+right*np.log(right)+(K-1)*wrong*np.log(wrong)
    value=vis*mi*(1-np.exp(-u/.12))
    return int(left[value.argmax()])
def trace(n,read,cfg,mode='mix',policy='active',gain=1.):
    chosen=[];Q=[];total=0.;path=[]
    for j in range(6):
        k=j if j<2 else propose(n,chosen,Q,p,cfg,policy)
        assert k not in chosen
        z,quality=view(read(k),cfg,mode)
        total=total+z
        Q.append(quality);chosen.append(k)
        evidence=total/np.sqrt(j+1)
        p=soft(gain*evidence)
        if j>=1:path.append((chosen.copy(),int(sum(v[0] for v in Q)),evidence.copy()))
    return path
def replay(row,cfg,mode,policy,gain):
    x,q,v,_,_=row
    return trace(len(v),lambda i:(x[i],q[i],v[i]),cfg,mode,policy,gain)
def choose(path,gain,threshold):
    for i,(ids,num,z) in enumerate(path):
        p=soft(gain*z)
        if num>=2 and p.max()>=threshold and (p==p.max()).sum()==1:return i
    return -1
def fit():
    samples=[r for m in train for r in data(m)]
    validation=[r for m in cal for r in data(m)]
    cfg=learn(samples)
    cfg['forecast']=forecast(samples,cfg)
    for mode in ['mix','plain','sky']:
        paths=[replay(r,cfg,mode,'space',1) for r in validation]
        Z=np.array([x[-1] for path in paths for x in path])
        y=np.repeat([r[3] for r in validation],5)
        loss=[]
        for gain in [.125,.25,.5,.75,1.,1.5,2.,3.,4.]:
            loss.append([float(-np.log2(soft(gain*Z)[np.arange(len(y)),y]).mean()),gain])
        cfg[mode]=dict(loss=loss,gain=min(loss)[1])
    gain=cfg['mix']['gain']
    paths=[replay(r,cfg,'mix','active',gain) for r in validation]
    table=[]
    for t in [.75,.8,.85,.9,.925,.95,.975,.99,.995,.999,1.01]:
        accepted=errors=cost=0
        for path,row in zip(paths,validation):
            i=choose(path,gain,t)
            accepted+=int(i>=0);errors+=int(i>=0 and path[i][2].argmax()!=row[3])
            cost+=len(path[i][0])
        table.append([t,accepted,errors,cost/len(paths)])
    cfg['calibration']=table
    cfg['threshold']=min(t for t,n,e,c in table if e<=.1*n)
    return cfg
if __name__=='__main__':
    cfg=fit()
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
    print(cfg['w'],cfg['a'],cfg['threshold'],cfg['calibration'])
