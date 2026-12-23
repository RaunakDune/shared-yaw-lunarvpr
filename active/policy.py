"""Next-view selection. Run from active/ with NumPy."""
import numpy as np
import json,csv,sys,hashlib
from pathlib import Path
train=[0,2,4,6]
test=[1,3,5,7]
apollo=[15,16,17]

def soft(x):
    w=np.exp(x-x.max(-1,keepdims=True))
    return w/w.sum(-1,keepdims=True)

def entropy(p):
    return -(p*np.log2(p.clip(1e-300))).sum(-1)

def gain(p,Q):
    # Q[s,a,z] is the predictive channel after integrating over heading.
    return entropy((p[:,None,None]*Q).sum(0))-p@entropy(Q)

def channel(H,scale):
    # Ten bins of 5 degrees. Remove constant and linear tilt.
    X=H[..., (np.arange(72)[:,None]+np.arange(-5,5))%72]
    basis=np.linalg.qr(np.polynomial.legendre.legvander(np.linspace(-1,1,10),5))[0][:,2:]
    prob=1/(1+np.exp(-(X@basis/scale).clip(-32,32)))
    bits=np.arange(16)[:,None]>>np.arange(4)&1
    Q=np.where(bits,prob[...,None,:],1-prob[...,None,:]).prod(-1)
    np.testing.assert_allclose(Q.sum(-1),1,atol=1e-10)
    return Q

def load(m):
    d=np.load(f'../marginal/input{m}.npz')
    if m<8:
        groups=np.arange(144).reshape(12,12)
        y=np.arange(12)
    else:
        lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[]
        for j in np.unique(lab['pan']):
            ix=np.where(lab['pan']==j)[0]
            groups.append(ix[np.argsort(lab['frame'][ix])])
        y=np.load(f'../inverse/prior{m}.npz')['y']
    H=np.load(f'../adjustment/proposals{m}.npz')['bank'].astype(float)
    H=H.reshape(len(H),5,72,50).mean(-1)
    return groups,y,H,d['P'].astype(float),d['B'].astype(float)

def headings(n):
    phase=np.tile(np.arange(36)*2,2)
    step=np.repeat([-1,1],36)*min(24,360/n)/5
    return np.rint(phase[:,None]+step[:,None]*np.arange(n)).astype(int)%72

def state(P,B,chosen,h,temp):
    # Only acquired rows contribute. Station and conditional yaw beliefs.
    peaks=P[chosen]
    u=2*(peaks[...,0]+4*B[chosen,:,:,0])
    score=np.logaddexp.reduce(u,axis=-1).sum(0)/np.sqrt(len(chosen))
    p=soft(temp*(score-score.mean()))
    delta=(peaks[...,1,None]-5*h[:,chosen].T[:,None,None,:]+180)%360-180
    mass=(soft(u)[...,None]*np.exp(-.5*(delta/18)**2)).sum(2)
    mass=np.where(peaks[:,:,0,0,None]==0,1,mass)
    return p,soft(np.log(mass+.01).sum(0))

def forecast(Q,w,h):
    # Marginalize the direction of the sweep and initial heading.
    return np.einsum('sk,skaz->saz',w,Q[:,h])

def spread(n,chosen):
    t=np.abs(np.arange(n)[:,None]-chosen)
    return int(np.minimum(t,n-t).min(1).argmax())

def run(P,B,Q,temp,mode,seed=0,stop=8):
    n=len(P)
    h=headings(n)
    rng=np.random.default_rng(seed)
    chosen=[0,1]
    result={}
    while True:
        p,w=state(P,B,chosen,h,temp)
        if len(chosen) in [2,4,6,8,n]:
            result[len(chosen)]=(p,chosen.copy())
        if len(chosen)>=min(n,stop):return result
        if mode=='eig':
            g=gain(p,forecast(Q[:,0],w,h))
            g[chosen]=-np.inf
            j=int(g.argmax())
        elif mode=='spread':j=spread(n,chosen)
        elif mode=='random':j=int(rng.choice(np.setdiff1d(np.arange(n),chosen)))
        else:j=len(chosen)
        chosen.append(j)

def fit():
    data=[load(m) for m in train]
    losses=[]
    for t in [.125,.25,.5,1.,2.]:
        loss=[]
        for groups,y,H,P,B in data:
            for ids,s in zip(groups,y):
                out=run(P[ids],B[ids],None,t,'spread')
                loss.extend(-np.log2(p[s]) for p,_ in out.values())
        losses.append((np.mean(loss),t))
    t=min(losses)[1]
    scales=[]
    for scale in [.25,.5,1.,2.,4.,8.,16.,32.,64.]:
        loss=[]
        for groups,y,H,P,B in data:
            Q=channel(H,scale)
            for ids,s in zip(groups,y):
                out=run(P[ids],B[ids],Q,t,'eig')
                loss.extend(-np.log2(p[s]) for k,(p,_) in out.items() if k>2)
        scales.append((np.mean(loss),scale))
    return dict(temp=t,scale=min(scales)[1],temp_grid=losses,scale_grid=scales)

if __name__=='__main__':
    cfg=fit()
    print(cfg)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
