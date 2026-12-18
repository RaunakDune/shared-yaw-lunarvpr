"""KL-relaxed assignment and alternating angular bundle optimization."""
from pathlib import Path
import sys
from contextlib import chdir
sys.path.insert(0,str(Path('../continuous').resolve()))
from geo_fit import Scene,details,logits,network,contrast,base,b,p,e,marginal,normalize,M,create
from continuous_fit import linear,groups,start
import numpy as np

sigma=.018
def load(m,split):
    with chdir('../continuous'):
        return Scene(m,split)

def support(d,cam,k=6):
    # A fixed symmetric support per photograph. Include the original proposal.
    n=len(cam)
    order=cam.argsort(kind='stable')
    links=[np.arange(n)*(n+1)]
    for ids in np.split(order,np.flatnonzero(np.diff(cam[order]))+1):
        if len(ids)<2:continue
        K=min(k,len(ids)-1)
        A=d[ids]@d[ids].T
        np.fill_diagonal(A,-np.inf)
        target=ids[np.argpartition(-A,K-1,axis=1)[:,:K]]
        links.extend([(ids[:,None]*n+target).ravel(),(target*n+ids[:,None]).ravel()])
    return np.divmod(np.unique(np.concatenate(links)),n)

def transport(i,j,cost,mode,eps,rho,keep,steps=60):
    # Unit target marginals. Reference prior has unit row sums.
    n=i.max()+1
    degree=np.bincount(i)-1
    prior=np.where(i==j,np.where(degree[i]>0,keep,1.),(1-keep)/np.maximum(1,degree[i]))
    if mode=='identity':return (i==j).astype(float)
    if mode=='reject':
        return (i==j)*np.exp(-cost/(eps+2*rho))
    K=prior*np.exp(-cost/eps)
    if mode=='row':return K/np.bincount(i,K)[i]
    tau=1. if mode=='balanced' else rho/(rho+eps)
    v=np.ones(n)
    for it in range(steps):
        u=np.bincount(i,K*v[j])**(-tau)
        v=np.bincount(j,K*u[i])**(-tau)
    return K*u[i]*v[j]

def solve(obs,t,node,cam,params,mode='uot',focus=None,steps=10):
    eps,rho,keep=params
    c,d=obs[:,:3],obs[:,3:6]
    r0=obs[:,8];spread=(.8+np.log(obs[:,10]/obs[:,6]))/.012
    rel=.2+.8*obs[:,-1]
    N,K,F=int(t.max()+1),int(node.max()+1),int(cam.max()+1)
    P=start(c,d,t,r0,N)
    T=np.zeros((K,3));W=np.zeros((F,3))
    if mode in ('identity','reject'):
        i=j=np.arange(len(t))
    else:i,j=support(obs[:,3:6],cam)
    l=t[j]
    def geometry(T,W):
        return c+T[node],b.world(b.exp(-W),cam,d)
    def cost(P,T,W):
        C,D=geometry(T,W)
        v=P[l]-C[i]
        r=b.norm(v).clip(.02)
        raw=((v/r-D[i])**2).sum(1)+(np.log(r[:,0]/r0[i])/spread[i])**2
        return 1-rel[i]/(1+raw/sigma**2),raw
    def delta(ids,J,n,prior,reg):
        mat=J.transpose(0,2,1)*weight[:,None,None]
        A=groups(ids,mat@J,n)
        rhs=groups(ids,(mat@err[:,:,None])[:,:,0],n)+prior*reg
        lam=.0001*np.trace(A,axis1=1,axis2=2)+reg+1e-12
        return -np.linalg.solve(A+lam[:,None,None]*np.eye(3),rhs[:,:,None])[:,:,0]
    def penalty(T,W):return (T*T).sum()/400+(W*W).sum()/.035**2
    for k in range(steps):
        val,raw=cost(P,T,W)
        mass=transport(i,j,val,mode,eps,rho,keep)
        C,D=geometry(T,W)
        # Retain non-negligible gradient terms. Score using the entire support.
        w=mass*rel[i]/(sigma**2*(1+raw/sigma**2)**2)
        use=w>1e-4
        ii,tt,weight=i[use],l[use],w[use]
        err,H,G=linear(P[tt],C[ii],D[ii],r0[ii],spread[ii])
        dp=delta(tt,H,N,P,0.)
        dt=delta(node[ii],-H,K,T,1/400.)
        dw=delta(cam[ii],G,F,W,1/.035**2)
        if focus is not None:
            dt[np.arange(K)!=focus]=0
            dw[np.unique(cam[node!=focus])]=0
        before=mass@val+penalty(T,W)
        for alpha in (1.,.5,.25,.125,.0625):
            trial=P+alpha*dp,T+alpha*dt,W+alpha*dw
            if mass@cost(*trial)[0]+penalty(*trial[1:])<before:
                P,T,W=trial
                break
        else:break
    val,raw=cost(P,T,W)
    mass=transport(i,j,val,mode,eps,rho,keep,steps=500 if mode=='balanced' else 100)
    # One bounded scalar per initial track. Missing mass carries no credit.
    reward=np.bincount(j,mass*(1-val))
    score=np.mean(groups(t,reward,N)/np.bincount(t))
    return (P,T,W),score,(i,j,mass,val)

def whole(s,obs,params,mode):
    (P,T,W),score,plan=solve(obs[s.train],*s.arrays(s.train),params,mode,steps=14)
    T=np.pad(T,((0,len(s.y)-len(T)),(0,0)))
    W=np.pad(W,((0,len(s.cameras)-len(W)),(0,0)))
    return (P,T,W),plan

def rescore(s,obs,sol,params,mode):
    _,T,W=sol
    result=np.zeros(len(s.y))
    for j in s.dat:
        ids=np.unique(s.t[s.train&(s.i==j)])
        if not len(ids):continue
        use=np.isin(s.t,ids)
        t,i,c=s.arrays(use)
        x=obs[use].copy()
        x[:,:3]+=T[i]
        x[:,3:6]=b.world(b.exp(-W),c,x[:,3:6])
        scores=[]
        for y in [s.best[j],s.alt[j]]:
            col=5*y+s.offsets[j,y]
            x[i==j]=s.dat[j][col,s.train[s.i==j]]
            _,v,_=solve(x,t,i,c,params,mode,focus=j,steps=6)
            scores.append(v)
        result[j]=scores[0]-scores[1]
    return result
