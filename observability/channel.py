"""Uniform finite station channel. Angles and noise scales in degrees."""
import numpy as np
import json, math, csv
from pathlib import Path

train=[0,1,3,5,7,9]
test=[2,4,6,8,10,11]
missions=[15,16,17]
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def bank(m):
    return np.load(f'bank{m}.npz')['H'].astype(float).reshape(-1,5,9,72,10).mean(-1)

def make(H,ix,sigma,res=0,offset=1,tilt=.5):
    view=H[:,res,[[0],[0,1,2,3,4],[0,5,6,7,8]][offset]]
    a=ix*np.pi/36
    cov=sigma**2*np.eye(len(ix))+.4**2+tilt**2*np.cos(a[:,None]-a)
    W=np.linalg.inv(np.linalg.cholesky(cov)).T
    T=view[:,:,(np.arange(72)[:,None]+ix)%72].reshape(len(H),-1,len(ix))
    return T@W,W

def logp(M,X):
    n,k,l=M.shape
    D=M.reshape(-1,l)
    penalty=.5*(D*D).sum(1)
    out=[]
    for i in range(0,len(X),128):
        z=(X[i:i+128]@D.T-penalty).reshape(-1,n,k)
        top=z.max(2)
        out.append(top+np.log(np.exp(z-top[:,:,None]).sum(2)))
    return normalize(np.concatenate(out))

def normalize(z):
    z=z-z.max(1,keepdims=True)
    return z-np.log(np.exp(z).sum(1,keepdims=True))

def synth(m,H,sigma,res=0):
    d=np.load(f'../neighborhoods/block{m}.npz')
    x=d['query_sky'].reshape(-1,48,10).mean(-1)
    M,W=make(H,np.arange(48),sigma,res)
    return logp(M,x@W),d['y'].astype(int)

def fit():
    grid=[.2,.35,.5,.75,1.,1.5,2.,3.,4.,6.]
    loss=[]
    for m in train:
        H=bank(m)
        row=[]
        for s in grid:
            z,y=synth(m,H,s)
            row.append(float(-z[np.arange(len(y)),y].mean()/np.log(2)))
        loss.append(row)
    return dict(sigma=grid[np.argmin(np.mean(loss,0))],grid=grid,train=train,bits=loss)

def entropy(p):
    return -(p*np.log2(np.maximum(1e-300,p))).sum(-1)

def fano(h,n):
    lo,hi=0.,1-1/n
    for _ in range(55):
        x=(lo+hi)/2
        if entropy(np.array([x,1-x]))+x*np.log2(n-1)<h:lo=x
        else:hi=x
    return lo

def estimate(m,H,label,L,reps,sigma,res=0,offset=1,tilt=.5):
    M,_=make(H,np.arange(L),sigma,res,offset,tilt)
    n,k,_=M.shape
    rng=np.random.default_rng(36120+m*100+L)
    y=np.repeat(np.arange(n),reps)
    obs=M[y,rng.integers(k,size=len(y))]+rng.normal(size=(len(y),L))
    z=logp(M,obs)
    p=np.exp(z)
    h=entropy(p).mean()
    e=1-p.max(1)
    def se(a):
        return np.sqrt(a.reshape(n,reps).var(1,ddof=1).mean()/len(a))
    row=dict(region=m,case=label,arc=L*5,draws=len(y),bits=np.log2(n)-h,
             bits_se=se(entropy(p)),error=e.mean(),error_se=se(e),fano=fano(h,n),
             lower95=fano(h-np.log2(n)*np.sqrt(np.log(20)/(2*len(y))),n))
    pairs=[]
    if m>=15 and label=='native':
        for i in range(n):
            for j in range(i):
                q=np.exp(normalize(z[(y==i)|(y==j)][:,[j,i]]))
                r=q.min(1)
                genie=np.mean([.5*math.erfc(d/math.sqrt(8)) for d in np.linalg.norm(M[i]-M[j],axis=1)])
                pairs.append(dict(mission=m,arc=L*5,a=j,b=i,bits=1-entropy(q).mean(),
                    error=r.mean(),se=np.sqrt(r.reshape(2,-1).var(1,ddof=1).mean()/len(r)),genie=genie))
    return row,pairs

if __name__=='__main__':
    c=fit()
    print(c['sigma'],np.mean(c['bits'],0))
    Path('config.json').write_bytes((json.dumps(c,indent=2)+'\n').encode())
