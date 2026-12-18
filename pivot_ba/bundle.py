"""Sparse angular bundle adjustment. Rows of R are camera axes in world coordinates."""
import numpy as np
from itertools import combinations

def norm(x):
    return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x):
    return x/np.maximum(norm(x),1e-12)
def skew(a):
    x,y,z=np.moveaxis(a,-1,0)
    o=x*0
    return np.stack([o,-z,y,z,o,-x,-y,x,o],-1).reshape(*a.shape[:-1],3,3)
def exp(a):
    K=skew(a)
    t=norm(a)[...,None]
    return np.eye(3)+K*np.sinc(t/np.pi)+(K@K)*(.5*np.sinc(t/(2*np.pi))**2)
def tangent(u):
    a=unit(np.cross(u,np.eye(3)[np.argmin(abs(u),1)]))
    return np.stack([a,np.cross(u,a)],-1)
def forward(R):
    return unit(R[:,2]*[1,0,1])
def world(R,c,x):
    return np.einsum('ni,nij->nj',x,R[c])

def start(n,c,t,x):
    # Maximum-support spanning forest with robust pairwise Kabsch initialization.
    adj={}
    for l,r in pair_indices(t):
        for i,j in zip(l,r):
            adj.setdefault((c[i],c[j]),[]).append((i,j))
    graph=[[] for _ in range(n)]
    for (i,j),pairs in adj.items():
        if len(pairs)<4:continue
        a,b=np.array(pairs).T
        w=np.ones(len(a))
        for sigma in [.035,.015,.01]:
            U,_,V=np.linalg.svd((x[a]*w[:,None]).T@x[b])
            U[:,-1]*=np.linalg.det(U@V)
            L=U@V
            w=1/(1+(norm(x[a]@L-x[b]).ravel()/sigma)**2)
        graph[i].append((j,L.T,w.sum()))
        graph[j].append((i,L,w.sum()))
    R=np.tile(np.eye(3),(n,1,1))
    left=set(range(n))
    while left:
        root=min(left);left.remove(root)
        group=[root]
        while True:
            edges=[(w,i,j,r) for i in group for j,r,w in graph[i] if j in left]
            if not edges:break
            _,i,j,r=max(edges,key=lambda v:v[:3])
            R[j]=r@R[i]
            group.append(j)
            left.remove(j)
        up=unit(R[group,1].mean(0))
        axis=np.eye(3)[np.argmin(abs(up))]
        east=unit(np.cross(up,axis))
        R[group]=R[group]@np.stack([east,up,np.cross(east,up)],1)
    return R

def pair_indices(t):
    counts=np.bincount(t)
    offsets=np.cumsum(counts)-counts
    for a,b in combinations(range(int(counts.max())),2):
        i=offsets[counts>b]
        yield i+a,i+b

def initial_points(c,t,x,R,height):
    d=world(R,c,x)
    u=unit(np.stack([np.bincount(t,weights=v) for v in d.T],1))
    rho=np.maximum(-u[:,1]/height,.0001)
    return u,rho

def residual(R,b,u,rho,c,t,x):
    v=u[t]-b*rho[t,None]*forward(R)[c]
    return unit(v)-world(R,c,x)

def linear(R,b,u,rho,c,t,x):
    # Jacobians for angular residuals on the viewing sphere.
    h=forward(R)[c]
    d=world(R,c,x)
    v=u[t]-b*rho[t,None]*h
    m=unit(v)
    D=(np.eye(3)-m[:,:,None]*m[:,None,:])/norm(v)[:,:,None]
    a=R[c,2]
    H=(np.eye(3)-h[:,:,None]*h[:,None,:])*[1,0,1]/norm(a*[1,0,1])[:,:,None]
    J=skew(d)+b*rho[t,None,None]*(D@H@skew(a))
    C=np.concatenate([J,-rho[t,None,None]*(D@h[:,:,None])],2)
    B=tangent(u)
    P=D@np.concatenate([B[t],-b*h[:,:,None]],2)
    return m-d,C,P,B

def aggregate(t,v,n):
    z=np.zeros((n,*v.shape[1:]))
    np.add.at(z,t,v)
    return z

def scatter(index,v,n):
    return np.bincount(index.ravel(),weights=v.ravel(),minlength=n)

def fit(n,obs,moving=True,height=1.6,depth_sd=.05,steps=20):
    c,t=obs[:,:2].astype(int).T
    x=obs[:,2:]
    assert np.all(np.diff(t)>=0) and np.min(np.bincount(t))>=2
    R=start(n,c,t,x)
    b=.25 if moving else 0.
    u,rho=initial_points(c,t,x,R,height)
    N=3*n+1
    ids=np.c_[3*c[:,None]+np.arange(3),np.full(len(c),N-1)]
    pairs=list(pair_indices(t))
    rows=np.r_[np.arange(len(t)),np.concatenate([i for i,j in pairs])]
    cols=np.r_[np.arange(len(t)),np.concatenate([j for i,j in pairs])]
    def objective(R,b,u,rho):
        e=residual(R,b,u,rho,c,t,x)
        val=np.log1p((e*e).sum(1)/sigma**2).sum()
        val+=((rho-np.maximum(0,-u[:,1]/height))**2).sum()/depth_sd**2
        return val+(b/.75)**2
    damping=1.
    for iteration in range(steps):
        sigma=.019 if iteration<5 else .005
        e,C,P,B=linear(R,b,u,rho,c,t,x)
        if not moving:C[:,:,3]=0
        w=1/(sigma**2+(e*e).sum(1))
        Ct=C.transpose(0,2,1)*w[:,None,None]
        Pt=P.transpose(0,2,1)*w[:,None,None]
        K=Pt@C
        G=aggregate(t,Pt@P,len(u))
        gp=aggregate(t,(Pt@e[...,None])[...,0],len(u))
        # Soft inverse-range constraint from known observer height above local ground.
        J=np.c_[B[:,1,:]*(u[:,1:2]<0)/height,np.ones(len(u))]/depth_sd
        G+=J[:,:,None]*J[:,None,:]
        gp+=J*((rho-np.maximum(-u[:,1]/height,0))/depth_sd)[:,None]
        inv=np.linalg.inv(G+np.eye(3)*damping)
        U=K.transpose(0,2,1)@inv[t]
        gc=scatter(ids,(Ct@e[...,None]-U@gp[t,:,None])[...,0],N)
        H=scatter(ids[:,:,None]*N+ids[:,None,:],Ct@C,N*N).reshape(N,N)
        V=U[rows]@K[cols]
        V[:len(t)]*=.5
        D=scatter(ids[rows,:,None]*N+ids[cols,None,:],V,N*N).reshape(N,N)
        H-=D+D.T
        H[-1,-1]+=1/.75**2
        gc[-1]+=b/.75**2
        dc=-np.linalg.solve(H+np.eye(N)*damping,gc)
        dp=-(inv@(gp+aggregate(t,(K@dc[ids,None])[...,0],len(u)))[:,:,None])[...,0]
        before=objective(R,b,u,rho)
        for alpha in (1.,.5,.25,.125,.0625):
            trial=(R@exp(-alpha*dc[:-1].reshape(-1,3)),float(np.clip(b+alpha*dc[-1],0,.9)),
                   unit(u+alpha*(B@dp[:,:2,None])[...,0]),np.clip(rho+alpha*dp[:,2],0,1.1))
            if objective(*trial)<before:
                R,b,u,rho=trial
                damping=max(.1,damping*.4)
                break
        else:damping=min(1e6,10*damping)
    return R,b
