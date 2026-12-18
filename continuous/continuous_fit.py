"""Alternating damped Gauss-Newton bundle adjustment in lunar Cartesian coordinates."""
import numpy as np
from prepare import b

def groups(i,x,n):
    return b.aggregate(i,x,n)

def project(P,c):
    v=P-c
    r=b.norm(v).clip(.02)
    u=v/r
    J=(np.eye(3)-u[:,:,None]*u[:,None,:])/r[...,None]
    return u,r,J

def linear(P,C,D,r0,spread):
    u,r,J=project(P,C)
    # Chord residual and weak log-range prior from the source DEM.
    err=np.c_[u-D,np.log(r[:,0]/r0)/spread]
    H=np.concatenate([J,(u/r/spread[:,None])[:,None,:]],axis=1)
    G=np.concatenate([b.skew(D),np.zeros((len(u),1,3))],axis=1)
    return err,H,G

def start(c,d,t,r0,n):
    I=np.eye(3)-d[:,:,None]*d[:,None,:]
    mu=groups(t,c+d*r0[:,None],n)/np.bincount(t)[:,None]
    A=groups(t,I,n)
    y=groups(t,(I@(c-mu[t])[:,:,None])[:,:,0],n)
    P=mu+np.linalg.solve(A+1e-4*np.eye(3),y[...,None])[...,0]
    # Compare a ray intersection with the point proposed by the most central depth.
    a=np.flatnonzero(np.r_[True,np.diff(t)>0])
    z=np.r_[a[1:]-1,len(t)-1]
    candidates=np.stack([P,mu,c[a]+d[a]*r0[a,None],c[z]+d[z]*r0[z,None]])
    err=b.unit(candidates[:,t]-c)-d
    score=groups(t,np.log1p((err*err).sum(2)/.02**2).T,n)
    return candidates[score.argmin(1),np.arange(n)]

def fit(obs,t,node,cam,sigma=.018,moving=True,robust=True,steps=12,focus=None):
    # Every landmark has one free Cartesian point. A panorama shares a translation
    # across its photographs and each photograph has a free rotation correction.
    c,d=obs[:,:3],obs[:,3:6]
    r0=obs[:,8]
    spread=(.8+np.log(obs[:,10]/obs[:,6]))/.012
    reliability=.2+.8*obs[:,-1]
    N,K,F=int(t.max()+1),int(node.max()+1),int(cam.max()+1)
    assert np.all(np.diff(t)>=0) and min(np.bincount(t))>=2
    P=start(c,d,t,r0,N)
    T=np.zeros((K,3));W=np.zeros((F,3))
    ts,ws=20.,.035
    def geometry(T,W):
        return c+T[node],b.world(b.exp(-W),cam,d)
    def objective(P,T,W):
        C,D=geometry(T,W)
        v=P[t]-C
        r=b.norm(v).clip(.02)
        e=np.sum((v/r-D)**2,1)+(np.log(r[:,0]/r0)/spread)**2
        loss=e/(sigma**2+e) if robust else e/sigma**2
        return np.dot(reliability,loss)+np.sum((T/ts)**2)+np.sum((W/ws)**2),e
    def delta(ids,J,n,prior,reg):
        mat=J.transpose(0,2,1)*weight[:,None,None]
        A=groups(ids,mat@J,n)
        rhs=groups(ids,(mat@err[:,:,None])[:,:,0],n)+prior*reg
        lam=.0001*np.trace(A,axis1=1,axis2=2)+reg+1e-12
        return -np.linalg.solve(A+lam[:,None,None]*np.eye(3),rhs[:,:,None])[:,:,0]
    rejected=np.zeros(len(c),bool)
    for k in range(steps):
        C,D=geometry(T,W)
        err,H,G=linear(P[t],C,D,r0,spread)
        loss,raw=objective(P,T,W)
        if robust and k==steps//2:
            rejected=raw>(3*sigma)**2
        weight=reliability/sigma**2
        if robust:weight=weight/(1+raw/sigma**2)**2*(~rejected)
        dp=delta(t,H,N,P,0.)
        # Separate block updates with a common line search.
        if moving:
            dt=delta(node,-H,K,T,1/ts**2)
            dw=delta(cam,G,F,W,1/ws**2)
            if focus is not None:
                dt[np.arange(K)!=focus]=0
                dw[np.unique(cam[node!=focus])]=0
        else:dt=0.;dw=0.
        for alpha in (1.,.5,.25,.125,.0625):
            trial=P+alpha*dp,T+alpha*dt,W+alpha*dw
            if objective(*trial)[0]<loss:
                P,T,W=trial
                break
        else:
            if k>=steps//2:break
    C,D=geometry(T,W)
    loss,raw=objective(P,T,W)
    return P,T,W,raw,rejected,loss

def angles(obs,t,node,cam,T,W):
    # Leave one bearing per unseen track completely out of triangulation.
    C=obs[:,:3]+T[node]
    D=b.world(b.exp(-W),cam,obs[:,3:6])
    last=np.r_[np.diff(t)>0,True]
    P=start(C[~last],D[~last],t[~last],obs[~last,8],t.max()+1)
    a=2*np.arcsin((b.norm(b.unit(P-C[last])-D[last])[:,0]/2).clip(0,1))
    return np.rad2deg(a)
