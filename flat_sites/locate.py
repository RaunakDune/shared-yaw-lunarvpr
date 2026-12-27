"""Which candidate site does a panorama show? The skyline of a flat site is made by ground a few hundred meters away, so it changes when the camera moves by tens of meters.
Every candidate is therefore tried from a grid of positions around its listed coordinates. All views of a panorama share one heading, one tilt and one position."""
import json,sys
import numpy as np,torch
from pathlib import Path
from near import *
HERE=Path(__file__).resolve().parent
def lattice(radius=60.,step=6.):
    n=int(radius/step);g=np.arange(-n,n+1)*float(step);x,y=np.meshgrid(g,g);k=np.hypot(x,y)<=radius+1e-6;return np.c_[x[k],y[k]]
def level(d):
    """Rotation that best levels unit skyline directions d (n,3) with y up."""
    n=np.linalg.lstsq(np.c_[d[:,0],d[:,2]],-d[:,1],rcond=None)[0];up=np.array([n[0],1.,n[1]]);up/=np.linalg.norm(up)
    v=np.cross(up,[0,1.,0]);c=up[1];K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+K+K@K/(1+c)
def line(e,f,least=.1):
    """Usable columns of one view: those near a robust straight line through its skyline. Lander and equipment stand far above it."""
    u=18+5*np.arange(96);k=np.flatnonzero(e[:,1]>=least);ok=np.zeros(96,bool)
    if len(k)<12:return ok
    v=e[k,0];w=np.ones(len(k))
    for _ in range(12):p=np.polyfit(u[k],v,1,w=np.sqrt(w));d=abs(v-np.polyval(p,u[k]));w=1/np.maximum(d,1.)
    ok[k[d<=max(1.5*f*np.pi/180,6*np.median(d))]]=True;return ok
def stitch(edge,f,Rot,group,least=.1):
    """Skyline of every view on the half degree azimuth grid of its linked group, after leveling the group. Returns y, m (V,A) and the group of each view."""
    V=len(edge);f=np.broadcast_to(np.asarray(f,float),V);u=18+5*np.arange(96);y=np.zeros((V,A));m=np.zeros((V,A));D=[]
    for i in range(V):r=np.c_[(u-255.5)/f[i],-(edge[i,:,0]-255.5)/f[i],np.ones(96)];r/=np.linalg.norm(r,axis=1,keepdims=True);D.append(r@Rot[i].T)
    ok=np.array([line(edge[i],f[i],least) for i in range(V)])
    ok&=(ok.mean(1)>=.15)[:,None]
    for g in np.unique(group):
        v=[i for i in np.flatnonzero(group==g) if ok[i].any()]
        if not v:continue
        Q=np.eye(3)
        for _ in range(3):
            d=np.concatenate([D[i][ok[i]]@Q.T for i in v])
            if len(v)>1:Q=level(d)@Q
            else:   # one view alone: take out its own mean and slope
                Q=level(d)@Q
        for i in v:
            d=D[i]@Q.T;a=np.rad2deg(np.unwrap(np.arctan2(d[:,0],d[:,2])))*2;e=np.rad2deg(np.arcsin(d[:,1]));o=np.argsort(a);a,e,k=a[o],e[o],ok[i][o].astype(float);b=np.arange(int(np.ceil(a[0])),int(np.floor(a[-1]))+1);y[i,b%A]=np.interp(b,a,e);m[i,b%A]=(np.interp(b,a,k)>.99)
    return y,m,group
def views(h,w,y,m,tau,chunk=600):
    """Per view terms after its own tilt error of SD tau (degrees) is integrated out: cost c - 2 t.b + t.B t for a shared tilt t."""
    for q in range(0,len(h),chunk):yield q,terms(h[q:q+chunk],w[q:q+chunk],y,m,tau)
def terms(h,w,y,m,tau):
    dev=h.device;a=AZ.to(dev).float();s,c=torch.sin(a),torch.cos(a);f=lambda x:torch.fft.rfft(x,dim=-1);M,Y,Y2=f(m).conj()[:,None],f(m*y).conj()[:,None],f(m*y*y).conj()[:,None];inv=lambda x:torch.fft.irfft(x,n=A,dim=-1)
    W,H,HH=f(w)[None],f(w*h)[None],f(w*h*h-torch.log(w))[None];e=inv(HH*M)-2*inv(H*Y)+inv(W*Y2)
    g=torch.stack([inv(f(w*b)[None]*Y)-inv(f(w*h*b)[None]*M) for b in (c,s)],-1);N=[inv(f(w*b)[None]*M) for b in (c*c,c*s,s*s)];p=1/tau**2;k0,k1,k2=N[0]+p,N[1],N[2]+p;d=k0*k2-k1*k1;i0,i1,i2=k2/d,-k1/d,k0/d
    v=torch.stack([i0*g[...,0]+i1*g[...,1],i1*g[...,0]+i2*g[...,1]],-1);return e-(v*g).sum(-1),v*p,torch.stack([p*(1-i0*p),-p*p*i1,p*(1-i2*p)],-1)
def scores(h,d,y,m,group,q):
    """First pass, all positions and headings at once. For every linked group of views: log score (C,A) of each candidate skyline and heading, and the shared tilt there.
    q: s0 noise (deg), s1 map error (m), tau tilt error of a view (deg), psi heading error of a view (deg), big prior of the shared tilt, cut bound on the evidence of a view, a weight of correlated columns, eps share of false columns."""
    dev=h.device;y=torch.as_tensor(y,dtype=torch.float32,device=dev);m=torch.as_tensor(m,dtype=torch.float32,device=dev);use=m.sum(1)>0;y,m=y[use],m[use];G=np.asarray(group)[use.cpu().numpy()];out=[]
    if not len(y):return out
    w=1/(q['s0']**2+torch.rad2deg(q['s1']/d)**2);T=[torch.cat(z,1) for z in zip(*[t for _,t in views(h,w,y,m,q['tau'])])];K=2*int(round(1.5*q['psi']));dl=list(range(-K,K+1,2));p=1/q['big']**2
    for g in np.unique(G):
        v=torch.as_tensor(np.flatnonzero(G==g),device=dev);c,b,B=(t[v] for t in T);r=torch.ones_like(c);b1,B1=b,B
        for it in range(q.get('iter',2)):
            S=(r[...,None]*B1).sum(0);t=(r[...,None]*b1).sum(0);k0,k1,k2=S[...,0]+p,S[...,1],S[...,2]+p;D=k0*k2-k1*k1;x=(k2*t[...,0]-k1*t[...,1])/D;z=(k0*t[...,1]-k1*t[...,0])/D;J=None
            for o in (dl if len(v)>1 else [0]):         # the view's own heading is off by o half degrees, with the shared tilt held
                cc,bb,BB=(torch.roll(u,-o,2) for u in (c,b,B)) if o else (c,b,B);u=q['a']*(cc-2*(x*bb[...,0]+z*bb[...,1])+x*x*BB[...,0]+2*x*z*BB[...,1]+z*z*BB[...,2])+(o/2/q['psi'])**2
                if J is None:J=u.clone();b1,B1=bb.clone(),BB.clone()
                else:h1=u<J;J=torch.where(h1,u,J);b1=torch.where(h1[...,None],bb,b1);B1=torch.where(h1[...,None],BB,B1)
            J=J-J.amin((1,2),keepdim=True);r=torch.sigmoid(.5*(q['cut']-J))
        out.append((torch.logaddexp(-.5*J,torch.full_like(J,-.5*q['cut'])).sum(0)-.5*p*(x*x+z*z),x,z,y[v],m[v]))
    return out
def fine(h,d,c,s,th,y,m,q,iters=4):
    """Second pass for hypotheses (candidate c, heading s, tilt th) of one group: bin by bin likelihood with false columns. Returns the evidence of each view (H,V) as costs, the tilts and the share of columns used."""
    dev=h.device;V=len(y);m=m>0;H=len(c);ang=AZ.to(dev).float();B=torch.stack([torch.cos(ang),torch.sin(ang)],-1);K=int(round(3*q['psi'])) if V>1 else 0;eps=q['eps'];cols=m.any(0).nonzero()[:,0];yy=y[:,cols];mm=m[:,cols].float()[None];u=mm.expand(H,-1,-1);p=1/q['tau']**2/q['a'];big=1/q['big']**2/q['a']
    for it in range(iters):
        J=None
        for o in range(-K,K+1):
            j=(cols[None]+s[:,None]+o)%A;hh=h[c[:,None],j];w=1/(q['s0']**2+torch.rad2deg(q['s1']/d[c[:,None],j])**2);b=B[j];b0,b1=b[:,None,:,0],b[:,None,:,1];r0=yy[None]-hh[:,None]-(b*th[:,None]).sum(-1)[:,None];W=u*w[:,None]
            g0,g1=(W*r0*b0).sum(-1),(W*r0*b1).sum(-1);k0,k1,k2=(W*b0*b0).sum(-1)+p,(W*b0*b1).sum(-1),(W*b1*b1).sum(-1)+p;D=k0*k2-k1*k1;f0,f1=(k2*g0-k1*g1)/D,(k0*g1-k1*g0)/D
            r=r0-f0[...,None]*b0-f1[...,None]*b1;n=torch.sqrt(w)[:,None]*torch.exp(-.5*r*r*w[:,None])*(1-eps)*.3989;cost=-(torch.log(n+eps/10)*mm).sum(-1)+.5*p*(f0*f0+f1*f1)+.5*(o/2/q['psi'])**2/q['a'];un=n/(n+eps/10)*mm
            if J is None:J,U,F0,F1=cost,un,f0,f1
            else:t=cost<J;J=torch.where(t,cost,J);U=torch.where(t[...,None],un,U);F0=torch.where(t,f0,F0);F1=torch.where(t,f1,F1)
        u=U;S=torch.sigmoid(q['a']*(J.amin(0,keepdim=True)-J)+.5*q['cut']);th=th+torch.stack([(S*F0).sum(1),(S*F1).sum(1)],-1)*p/(S.sum(1,keepdim=True)*p+big)
    return J,th,u.sum((1,2))/mm.sum()
def locate(h,d,y,m,group,q,sites,npos=24,nhead=4):
    """Log score of every site, averaged over positions, and the best position and heading at each site. h, d (sites x positions, A)."""
    dev=h.device;G=scores(h,d,y,m,group,q);C=len(h);P=C//sites
    if not G:return torch.zeros(sites,device=dev),None
    tot=sum(torch.logsumexp(g[0],-1) for g in G);npos=min(npos,P);_,ix=tot.reshape(sites,P).topk(npos,1);cs=(ix+torch.arange(sites,device=dev)[:,None]*P).reshape(-1);out=torch.zeros(len(cs),device=dev);info=[]
    for L,x,z,yv,mv in G:
        l=L[cs];pk=torch.nn.functional.max_pool1d(torch.cat([l[:,-2:],l,l[:,:2]],1)[:,None],5,1)[:,0];_,s=torch.where(l>=pk,l,torch.full_like(l,-1e9)).topk(nhead,1);c=cs[:,None].expand(-1,nhead).reshape(-1);s=s.reshape(-1);J,th,use=fine(h,d,c,s,torch.stack([x[c,s],z[c,s]],-1),yv,mv,q)
        e=torch.logaddexp(-q['a']*(J-J.amin(0,keepdim=True)),torch.full_like(J,-.5*q['cut'])).sum(1)-.5*(th*th).sum(-1)/q['big']**2;e=e.reshape(len(cs),nhead);out+=torch.logsumexp(e,1);i=e.argmax(1)+torch.arange(len(cs),device=dev)*nhead;info.append((s[i],use[i],len(yv)))
    o=out.reshape(sites,npos);b=o.argmax(1)+torch.arange(sites,device=dev)*npos;main=max(info,key=lambda t:t[2]);return torch.logsumexp(o,1)-np.log(P),dict(position=(cs[b]%P).cpu().numpy(),heading=(main[0][b]/2).cpu().numpy(),used=main[1][b].cpu().numpy())
