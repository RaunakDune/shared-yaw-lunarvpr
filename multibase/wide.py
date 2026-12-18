"""Independent panorama matches. Infer rotation and horizontal displacement from training rays."""
from geometry import *

def align(x,y,w):
    U,_,V=np.linalg.svd((x*w[:,None]).T@y)
    U[:,-1]*=np.linalg.det(U@V)
    return U@V

def fit(x,y,move):
    # y @ A expressed in the frame of the first camera's local vertical.
    T=np.zeros(3)
    inv=np.maximum(-x[:,1]/1.6,0)
    A=align(y,x,np.ones(len(x)))
    for sd in [.14,.08,.04,.02,.01,.006]:
        for _ in range(5):
            z=x-inv[:,None]*T
            u=b.unit(z)
            q=y@A
            J=(np.eye(3)-u[:,:,None]*u[:,None,:])/b.norm(z)[:,:,None]
            jac=np.concatenate([b.skew(q),-J[:,:,[0,2]]*inv[:,None,None]],axis=2)
            err=u-q
            w=1/(sd*sd+(err*err).sum(1))
            mat=jac.reshape(-1,5)
            lhs=mat.T*np.repeat(w,3)
            delta=-np.linalg.solve(lhs@mat+np.diag([1,1,1,.25,.25]),lhs@err.ravel())
            A=A@b.exp(-delta[:3])
            if move:T[[0,2]]+=delta[3:]
    return A,T

def widepair(x,y,R,seed):
    take=np.random.default_rng(seed).permutation(len(x))%4!=0
    d=x@R
    # Fit a static control with the identical angular loss.
    rot=align(y[take],d[take],np.ones(take.sum()))
    for sd in [.14,.08,.04,.02,.01,.006]:
        for _ in range(5):
            w=1/(sd**2+((d[take]-y[take]@rot)**2).sum(1))
            rot=align(y[take],d[take],w)
    A,T=fit(d[take],y[take],True)
    span=np.linalg.norm(T)
    valid=~take
    inv=np.maximum(-d[:,1]/1.6,0)
    err=np.linalg.norm(b.unit(d-inv[:,None]*T)-y@A,axis=1)
    pure=np.linalg.norm(d-y@rot,axis=1)
    keep=(err<.018)&take
    ok=(.4<span<12 and keep.sum()>=8 and (inv[keep]>.03).sum()>=4
        and np.median(err[valid])<.015 and np.median(err[valid])<.8*np.median(pure[valid]))
    # Withheld rays used for pair acceptance are excluded from terrain scoring.
    D=np.stack([d[keep],y[keep]@A],1).reshape(-1,3)
    if not ok:return np.empty((0,8)),span,np.median(err[valid]),np.median(pure[valid])
    n=keep.sum()
    r,e,l,s,_=triangulate(np.tile([0,1],n),np.repeat(np.arange(n),2),D,np.stack([np.zeros(3),T]))
    return np.c_[np.zeros(n),x[keep],r,e,l,s],span,np.median(err[valid]),np.median(pure[valid])

def synthetic_pair(m,j,pts,C,R):
    rng=np.random.default_rng(9113+100*m+j)
    dist=[0,1,3,5][(m//2+j)%4]
    i=0
    S=R[i]
    T=b.unit(S[0]*[1,0,1])*dist
    x=(pts-C[i])@S.T
    y=(pts-C[i]-T)@S.T
    masks=[(u[:,2]>0)&(np.abs(u[:,:2])<.444*u[:,2:]).all(1) for u in (x,y)]
    ids=np.flatnonzero(masks[0]&masks[1])
    x,y=[b.unit(b.unit(a[ids])+rng.normal(0,.0014,(len(ids),3))) for a in (x,y)]
    bad=rng.random(len(y))<.07
    y[bad]=y[bad][rng.permutation(bad.sum())]
    return i,x,y,dist

def proposed(m,groups):
    rows=np.load('overlap.npz')[str(m)]
    belong={int(i):(j,k) for j,group in enumerate(groups) for k,i in enumerate(group)}
    out=[[] for _ in groups]
    for i,l in np.unique(rows[:,:2].astype(int),axis=0):
        a=rows[(rows[:,0]==i)&(rows[:,1]==l)]
        for src,dst,x,y in [(i,l,a[:,2:5],a[:,5:]),(l,i,a[:,5:],a[:,2:5])]:
            j,k=belong[src]
            assert j!=belong[dst][0]
            out[j].append((k,x,y,belong[dst][0]))
    return out
