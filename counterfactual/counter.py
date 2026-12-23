"""Paired held-out evidence under fixed-center and refined observer models."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
sys.path.insert(0,str(Path('../threeway').resolve()))
from select_cv import evidence,logp,train,test
sys.path.insert(0,str(Path('../discriminate').resolve()))
from experiment import distance
penalties=[.003,.01,.03,.1,.3,1.,3.]
scales=[0,.125,.25,.5,1.,2.,4.,8.,16.,32.]
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)

def read(m):
    d=np.load(f'../threeway/run{m}.npz')
    a=d['data'].astype(float)
    assert sorted(d['split'][:,6:].ravel())==list(range(8))
    assert np.all(np.sort(d['split'])==np.arange(8))
    if m<12:
        src=np.load(f'../neighborhoods/block{m}.npz')
        U=src['U'].astype(float)*16
        xy=src['xy']
        D=np.linalg.norm(xy[:,None]-xy,axis=-1)
    else:
        src=np.load(f'../inverse/prior{m}.npz')
        U=src['U']
        D=distance(m)*1000
    s=a[...,8:].reshape(*a.shape[:3],2,2,16)
    return dict(m=m,U=U,y=src['y'],D=D,state=a[...,:8],A=s[...,0,:],B=s[...,1,:])

def fitting_features(state,A,D):
    # No withheld scores, station labels, identifiers or all-frame logits.
    gap=np.linalg.norm(state[...,:2]-state[...,2:4],axis=-1)
    spread=np.sqrt(state[...,4:6].mean(-1))
    offset=np.linalg.norm(state[...,6:8],axis=-1)
    score=evidence(A)
    change=score[...,1]-score[...,0]
    def sun(a):
        z=a*24
        return np.exp(z-np.logaddexp.reduce(z,axis=-1)[...,None])
    p=sun(A[...,1,:]);q=sun(A[...,0,:])
    concentration=np.square(p).sum(-1)
    shift=1-np.sqrt(p*q).sum(-1)
    F=np.stack([gap,spread,offset,score[...,0],change,concentration,shift],-1)
    left=F[:,:,None];right=F[:,None,:]
    delta=left-right
    distance_feature=np.broadcast_to(np.log1p(D.clip(0,1200)/100)[None,:,:,None,None],delta.shape[:-1]+(1,))
    sym=np.concatenate([(left+right)/2,abs(delta),distance_feature],-1)
    return np.concatenate([sym,delta],-1)

def prepare(m):
    d=read(m)
    d['X']=fitting_features(d['state'],d['A'],d['D'])
    H=evidence(d['A']+d['B'])-evidence(d['A'])
    g=H[...,1]-H[...,0]
    d['gain']=g
    d['delta']=g[:,:,None]-g[:,None,:]
    d['sign']=np.sign(d['delta'])
    return d

def target(d,x):
    # True-vs-rival orientation is used only in supervised fitting and reporting.
    y=d['y'];i,j=np.where(np.arange(x.shape[1])[None,:]!=y[:,None])
    return x[i,y[i],j]

def examples(d,mode):
    x=target(d,d['X'])
    if mode=='symmetric':x=x[...,:15]
    s=target(d,d['sign'])
    # Half the training mass is uniform and half goes to the three nearest
    # geographic alternatives, independent of the recorded image scores.
    D=d['D'];order=np.argsort(D,axis=1)[:,1:4]
    near=(np.arange(len(D))[None,:,None]==order[:,None,:]).any(-1)
    y=d['y'];i,j=np.where(np.arange(len(D))[None,:]!=y[:,None])
    w=.5/(len(D)-1)+.5*near[y[i],j]/3.
    w=np.broadcast_to(w[:,None],s.shape)
    return x[s!=0],(s[s!=0]>0).astype(float),w[s!=0]

def fit(data,lam):
    X,y,w=[np.concatenate(a) for a in zip(*data)]
    w=w/w.sum()
    mu=w@X
    sd=np.sqrt(w@(X-mu)**2).clip(1e-6)
    X=np.c_[np.ones(len(y)),(X-mu)/sd]
    theta=np.zeros(X.shape[1])
    ridge=np.diag([0.]+[lam]*(len(theta)-1))
    for _ in range(30):
        p=1/(1+np.exp(np.clip(-X@theta,-60,60)))
        grad=X.T@(w*(p-y))+ridge@theta
        h=(X.T*(w*p*(1-p)))@X+ridge
        step=np.linalg.solve(h,grad)
        theta-=step
        if abs(step).max()<1e-9:break
    return dict(mu=mu.tolist(),sd=sd.tolist(),theta=theta.tolist(),constant=float(w@y))

def logits(x,c):
    n=len(c['mu'])
    return (((x[...,:n]-c['mu'])/c['sd'])@c['theta'][1:]+c['theta'][0]).clip(-12,12)

def ratios(z,s):
    # Event signs reverse when the candidate identities are interchanged.
    return np.where(s==0,0,np.logaddexp(0,s*z.swapaxes(1,2))-np.logaddexp(0,-s*z))

def corrections(d,models):
    X=d['X'];s=d['sign']
    z=logits(X,models['full'])
    sym=logits(X,models['symmetric'])
    p=models['full']['constant']
    pair=dict(counter=ratios(z,s),symmetric=ratios(sym,s),
              constant=s*np.log(p/(1-p)),raw=d['delta'],gate=d['delta']*(sym>0),
              reverse=ratios(z,-s))
    prior=np.exp(logp(d['U']))
    out={}
    for name,a in pair.items():
        np.testing.assert_allclose(a,-a.swapaxes(1,2),atol=1e-9)
        out[name]=(a.mean(3)*prior[:,None,:]).sum(2)
    return out

def calibrate():
    assert not Path('freeze.sha256').exists()
    scenes=[prepare(m) for m in train]
    params={};cv={};oof=[{} for _ in scenes]
    for mode in ['full','symmetric']:
        data=[examples(d,mode) for d in scenes]
        cv[mode]={}
        for lam in penalties:
            scores=[]
            for i,(x,y,w) in enumerate(data):
                z=logits(x,fit(data[:i]+data[i+1:],lam))
                scores.append(float(np.average(np.logaddexp(0,z)-y*z,weights=w)))
            cv[mode][lam]=float(np.mean(scores))
        best=min(penalties,key=cv[mode].get)
        params[mode]=fit(data,best)
        for i in range(len(data)):
            oof[i][mode]=fit(data[:i]+data[i+1:],best)
        print(mode,cv[mode],best,params[mode]['constant'])
    corr=[corrections(d,c) for d,c in zip(scenes,oof)]
    U,y=[np.concatenate([d[k] for d in scenes]) for k in ('U','y')]
    weights={}
    for k in corr[0]:
        if k=='reverse':continue
        x=np.concatenate([a[k] for a in corr])
        losses=[float(-logp(U+w*x)[np.arange(len(y)),y].mean()) for w in scales]
        weights[k]=dict(loss=losses,best=scales[np.argmin(losses)],positive=scales[1+np.argmin(losses[1:])])
        print(k,weights[k]['best'],np.round(losses,5))
    cfg=dict(models=params,cv=cv,weights=weights,scales=scales)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def verify():
    for row in Path('freeze.sha256').read_text().splitlines():
        h,name=row.split(maxsplit=1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def evaluate(ms,tag):
    verify()
    cfg=json.load(open('config.json'))
    station=[];pairs=[];archive={}
    for m in ms:
        d=prepare(m)
        X=d['X'];s=d['sign']
        z=logits(X,cfg['models']['full'])
        sym=logits(X,cfg['models']['symmetric'])
        blind=(z-z.swapaxes(1,2))/2
        np.testing.assert_allclose(ratios(blind,s),0.,atol=1e-9)
        c=cfg['models']['full']['constant']
        scores={'baseline':d['U']}
        for k,v in corrections(d,cfg['models']).items():
            w=cfg['weights']['counter' if k=='reverse' else k]['best']
            scores[k]=d['U']+w*v
        for k,U in scores.items():
            archive[k+str(m)]=U
            for i,(t,l) in enumerate(zip(d['y'],logp(U))):
                p=np.exp(l);choice=p.argmax() if sum(l==l.max())==1 else -1
                station.append(dict(region=m,group=i,station=t,method=k,choice=choice,hit=int(choice==t),
                                    loss=-l[t],brier=1-2*p[t]+p@p,confidence=p.max()))
        L=ratios(z,s)
        for i,t in enumerate(d['y']):
            other=np.flatnonzero(np.arange(X.shape[1])!=t)
            rival=other[d['U'][i,other].argmax()]
            near=other[np.argsort(d['D'][t,other])[:3]]
            for j in other:
                for f in range(4):
                    idx=(i,t,j,f)
                    def prob(a):return 1/(1+np.exp(-a[idx]))
                    pairs.append(dict(region=m,group=i,station=t,rival=j,km=d['D'][t,j],fold=f,
                        strongest=int(rival==j),near=int(j in near),gain=d['delta'][idx],sign=int(s[idx]),
                        full=prob(z),symmetric=prob(sym),blind=prob(blind),constant=c,
                        other=1/(1+np.exp(-z[i,j,t,f])),llr=L[idx]))
    save(tag,station);save(tag+'_pairs',pairs)
    np.savez_compressed(tag+'.npz',**archive)

if __name__=='__main__':
    if sys.argv[1:]==['train']:calibrate()
    else:
        evaluate(test,'simulation')
        evaluate([15,16,17],'apollo')
