"""Relative rotations of a camera carried off the turning axis, estimated together with that offset. No map, no station, no ring closure.

Units: camera height above the ground is 1. Camera k sits at c_k = kappa (sin(psi_k + alpha), 0, cos(psi_k + alpha)) + e_k, psi_k its heading,
with a small unsteadiness e_k. The near ground is a plane of slopes (a, b) that passes one unit below the turning axis. A bearing x in camera i
meets it at inverse range w = max(0, a v_x + b v_z - v_y) / (1 + c_y - a c_x - b c_z), v = R_i x. Camera j sees that point along v + w (c_i - c_j).
Relief makes w uncertain by a fraction rel, which shifts the prediction along one known direction only. rel is chosen per sweep by likelihood."""
import numpy as np,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent.parent/'persistent'),str(Path(__file__).resolve().parent.parent/'verify')]
from tracker import exp,log
from motion import rotation
SIG=.0016                                # bearing noise, rad
FAR=.05                                  # inverse range added before the relative SD applies, distant relief
RELS=(.05,.1,.2,.4)                      # candidate relative SD of inverse range
OUT,AREA=.1,.02                          # share of false matches and the solid angle (sr) they may fall in
MEAN=np.array([.3,0,0,0]);SD=np.array([.3,np.deg2rad(20),.12,.12])      # offset / height, side angle, ground slopes
ES=.04                                   # SD of the unsteadiness per axis
TP=(np.deg2rad(-12),np.deg2rad(12),np.deg2rad(8))                       # pitch mean, SD, roll SD
EPS=1e-5;CAP=120
def center(R,e,g):p=np.arctan2(R[...,0,2],R[...,2,2])+g[1];return g[0]*np.stack([np.sin(p),0*p,np.cos(p)],-1)+e
def residual(Ri,Rj,ei,ej,x,y,g,rel,sig):
    """Whitened residual and half the log determinant of its covariance relative to sig^2 I."""
    v=np.einsum('nab,nb->na',Ri,x);ci=center(Ri,ei,g);w=np.maximum(0,g[2]*v[:,0]+g[3]*v[:,2]-v[:,1])/np.maximum(.3,1+ci[:,1]-g[2]*ci[:,0]-g[3]*ci[:,2]);d=ci-center(Rj,ej,g)
    q=v+w[:,None]*d;n=np.linalg.norm(q,axis=1,keepdims=True);u=q/n;h=(d-u*(u*d).sum(1,keepdims=True))/n;e=u-np.einsum('nab,nb->na',Rj,y)
    l=np.linalg.norm(h,axis=1);h=h/np.maximum(l,1e-12)[:,None];q=1+(rel*(w+FAR)*l/sig)**2
    return (e-(1-1/np.sqrt(q))[:,None]*(e*h).sum(1,keepdims=True)*h)/sig,.5*np.log(q)
def mixture(r,h,sig):
    """Gaussian plus a uniform density on the sphere: negative log likelihood and the probability of a true match."""
    a=(1-OUT)*np.exp(-.5*(r*r).sum(1)-h);b=OUT*2*np.pi*sig**2/AREA;return -np.log(a+b),a/(a+b)
def spanning(n,L):
    """Initial orientations from rotation-only links. Every connected set is leveled with its mean camera up axis."""
    R=np.tile(np.eye(3),(n,1,1));left=set(range(n));E=[(int(q[0]),int(q[1]),q[2],q[4:13].reshape(3,3)) for q in L];group=np.zeros(n,int);g=0
    while left:
        root=min(left);left.remove(root);S=[root]
        while True:
            c=[(w,i,j,M) for i,j,w,M in E if i in S and j in left]+[(w,j,i,M.T) for i,j,w,M in E if j in S and i in left]
            if not c:break
            _,i,j,M=max(c,key=lambda v:v[0]);R[j]=R[i]@M;S.append(j);left.remove(j)
        up=R[S][:,:,1].mean(0);up/=np.linalg.norm(up)
        if len(S)<4:up=R[S[0]]@np.array([0,np.cos(TP[0]),np.sin(TP[0])])
        f=R[S[0]][:,2];z=f-up*(f@up);z/=np.linalg.norm(z);R[S]=np.stack([np.cross(up,z),up,z])@R[S];group[S]=g;g+=1
    return R,group
def tilt(R):return np.r_[(np.arcsin(np.clip(R[:,1,2],-1,1))-TP[0])/TP[1],np.arctan2(R[:,1,0],R[:,1,1])/TP[2]]
def fit(n,M,R,e,g,rel,free,steps=25,start=12.):
    """Damped Gauss-Newton on the mixture likelihood with annealed noise. free marks the shared parameters that may move."""
    i,j=M[:,0].astype(int),M[:,1].astype(int);x,y=M[:,2:5].astype(float),M[:,5:8].astype(float);N=6*n+4;lam=1e-3;I=np.eye(3);d_=np.arange(n);free=np.asarray(free,bool);still=not free.any()
    f=lambda A,B,a,b,g,s:residual(A,B,a,b,x,y,g,rel,s*SIG)
    def cost(R,e,g,s):return mixture(*f(R[i],R[j],e[i],e[j],g,s),s*SIG)[0].sum()+.5*((tilt(R)**2).sum()+(((g-MEAN)/SD)**2)[free].sum()+(e**2).sum()/ES**2)
    ids=np.c_[6*i[:,None]+np.arange(6),6*j[:,None]+np.arange(6),np.tile(6*n+np.arange(4),(len(i),1))]
    for it in range(steps):
        s=max(1.,start*.6**it);r0,h0=f(R[i],R[j],e[i],e[j],g,s);W=mixture(r0,h0,s*SIG)[1];z=[]
        for c in range(3):z.append(f(exp(EPS*I[c])@R[i],R[j],e[i],e[j],g,s))
        for c in range(3):z.append(f(R[i],R[j],e[i]+EPS*I[c],e[j],g,s))
        for c in range(3):z.append(f(R[i],exp(EPS*I[c])@R[j],e[i],e[j],g,s))
        for c in range(3):z.append(f(R[i],R[j],e[i],e[j]+EPS*I[c],g,s))
        for c in range(4):z.append(f(R[i],R[j],e[i],e[j],g+EPS*np.eye(4)[c],s))
        A=np.stack([(q[0]-r0)/EPS for q in z],-1);B=np.stack([(q[1]-h0)/EPS for q in z],-1);AW=A*W[:,None,None]
        H=np.bincount((ids[:,:,None]*N+ids[:,None,:]).ravel(),(np.einsum('nea,neb->nab',AW,A)+W[:,None,None]*B[:,:,None]*B[:,None,:]).ravel(),N*N).reshape(N,N)
        G=np.bincount(ids.ravel(),(np.einsum('nea,ne->na',AW,r0)+W[:,None]*B).ravel(),N);p0=tilt(R);P=[(tilt(exp(EPS*I[c])@R)-p0)/EPS for c in range(3)]
        for c in range(3):
            v=P[c]*p0;G[6*d_+c]+=v[:n]+v[n:];H[6*d_+3+c,6*d_+3+c]+=1/ES**2;G[6*d_+3+c]+=e[:,c]/ES**2
            for q in range(3):v=P[c]*P[q];H[6*d_+c,6*d_+q]+=v[:n]+v[n:]
        k=6*n+np.arange(4);H[k,k]+=1/SD**2;G[k]+=(g-MEAN)/SD**2;z=np.r_[k[~free],(6*d_[:,None]+[3,4,5]).ravel()] if still else k[~free]
        H[z,:]=0;H[:,z]=0;H[z,z]=1;G[z]=0;f0=cost(R,e,g,s);ok=False
        for _ in range(6):
            d=-np.linalg.solve(H+lam*np.diag(np.diag(H)+1.),G);q=d[:6*n].reshape(n,6);T=exp(q[:,:3])@R;t=np.clip(g+d[6*n:],[0,-1,-.4,-.4],[1.2,1,.4,.4])
            if cost(T,e+q[:,3:],t,s)<f0:R,e,g=T,e+q[:,3:],t;lam=max(lam/5,1e-6);ok=True;break
            lam*=6
        if s==1. and (not ok or np.abs(d).max()<1e-6):break
    C=np.linalg.inv(H+1e-6*np.eye(N));r,h=f(R[i],R[j],e[i],e[j],g,1.);return dict(R=R,e=e,g=g,rel=rel,sd=np.sqrt(np.diag(C)[6*n:])*free,cost=float(cost(R,e,g,1.)),n=int((mixture(r,h,SIG)[1]>.5).sum()))
def solve(n,L,M,moving=True):
    """All orientations of a sweep with one offset, side angle and ground plane. moving=False keeps the camera on the axis."""
    R,group=spanning(n,L);g=MEAN.copy() if moving else np.zeros(4)
    if len(M):      # at most CAP matches per pair, evenly drawn, keep the joint fit quick
        key=M[:,0]*1000+M[:,1];o=np.argsort(key,kind='stable');u,c=np.unique(key,return_counts=True);b=np.r_[0,np.cumsum(c)[:-1]];M=M[np.concatenate([o[q+np.unique(np.linspace(0,k-1,min(k,CAP)).astype(int))] for q,k in zip(b,c)])]
    if not len(M):return dict(R=R,e=np.zeros((n,3)),g=g,rel=.2,sd=SD.copy(),group=group,n=0,cost=0.)
    if not moving:return dict(fit(n,M,R,np.zeros((n,3)),g,.2,[0,0,0,0]),group=group)
    s=fit(n,M,R,np.zeros((n,3)),g,.2,[1,1,1,1]);best=s
    for rel in RELS:
        t=fit(n,M,s['R'],s['e'],s['g'],rel,[1,1,1,1],8,1.)
        if t['cost']<best['cost']:best=t
    return dict(best,group=group)
def pair(Ri,R0,ei,ej,x,y,g,rel,steps=12):
    """One link on its own: orientation of camera j given camera i, the shared parameters and the matches of this pair only."""
    R=R0.copy();m=len(x);Ri=np.broadcast_to(Ri,(m,3,3));I=np.eye(3);f=lambda R,s:residual(Ri,np.broadcast_to(R,(m,3,3)),ei[None],ej[None],x,y,g,rel,s*SIG)
    for it in range(steps):
        s=max(1.,8*.5**it);r,h=f(R,s);W=mixture(r,h,s*SIG)[1];z=[f(exp(EPS*I[c])@R,s) for c in range(3)];A=np.stack([(q[0]-r)/EPS for q in z],-1);B=np.stack([(q[1]-h)/EPS for q in z],-1)
        H=np.einsum('nea,n,neb->ab',A,W,A)+np.einsum('na,n,nb->ab',B,W,B)+1e-3*np.eye(3);R=exp(-np.linalg.solve(H,np.einsum('nea,n,ne->a',A,W,r)+W@B))@R
    r,h=f(R,1.);ok=mixture(r,h,SIG)[1]>.5
    return R,int(ok.sum()),float(np.median(np.linalg.norm(r[ok],axis=1))*SIG) if ok.any() else 1.,float(np.rad2deg(np.sqrt(np.trace(np.linalg.inv(H))/3)))
def links(n,L,M,moving=True,seam=True,least=5):
    """Links in the format of the rotation-only matcher (i, j, matches, residual, rotation) plus the predicted SD in degrees.
    With seam=True the joint fit leaves out every pair that crosses from the last frame to the first, so the closing link is a test."""
    cut=lambda Q:Q[(Q[:,1]-Q[:,0]<=2)] if len(Q) and seam else Q
    s=solve(n,cut(L),cut(M),moving);out=[];key=M[:,0]*1000+M[:,1] if len(M) else np.zeros(0)
    for c in np.unique(key):
        q=M[key==c].astype(float);i,j=int(c//1000),int(c%1000)
        if len(q)<least:continue
        z=L[(L[:,0]==i)&(L[:,1]==j)] if len(L) else L;S=([s['R'][j]] if s['group'][i]==s['group'][j] else [])+([s['R'][i]@z[0][4:13].reshape(3,3)] if len(z) else [])
        best=max((pair(s['R'][i],R0,s['e'][i],s['e'][j],q[:,2:5],q[:,5:8],s['g'],s['rel']) for R0 in S),key=lambda r:r[1],default=None)
        if best is not None and best[1]>=least:out.append(np.r_[i,j,best[1],best[2],(s['R'][i].T@best[0]).ravel(),best[3]])
    return np.array(out).reshape(-1,14),s
