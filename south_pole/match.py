"""Station scores from the skyline and the light on it. The matcher of ../flat_sites and ../sun_heading with three additions.
1 Every view is compared with the true skyline and with the lit edge predicted for the known Sun, and keeps the better one.
2 Azimuths where a view shows no edge count as evidence for places where darkness is expected there.
3 The Sun headings of all views may be bent toward or away from the camera axis by one unknown amount per panorama, over which the score is averaged."""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;FLAT=Path(os.environ.get('FLAT',HERE.parent/'flat_sites')).resolve();SUNDIR=Path(os.environ.get('SUNDIR',HERE.parent/'sun_heading')).resolve();sys.path[:0]=[str(HERE),str(SUNDIR),str(FLAT)]
import numpy as np,torch
from light import *
import locate as base
BINS=72;U=18+5*np.arange(96)
def line(e,f,least,lim):
    """Usable columns of one view: those near a robust straight line through its skyline."""
    k=np.flatnonzero(e[:,1]>=least);ok=np.zeros(96,bool)
    if len(k)<12:return ok
    v=e[k,0];w=np.ones(len(k))
    for _ in range(12):p=np.polyfit(U[k],v,1,w=np.sqrt(w));d=abs(v-np.polyval(p,U[k]));w=1/np.maximum(d,1.)
    ok[k[d<=max(lim*f*np.pi/180,6*np.median(d))]]=True;return ok
def stitch(edge,f,Rot,group,q):
    """Skylines on the half degree azimuth grid of each linked group after leveling. Returns heights y, mask m of found edges, mask v of all azimuths in the field of view (V,A), and the azimuth of each camera axis."""
    V=len(edge);f=np.broadcast_to(np.asarray(f,float),V);y=np.zeros((V,A));m=np.zeros((V,A));vis=np.zeros((V,A));axis=np.zeros(V);D=[]
    for i in range(V):r=np.c_[(U-255.5)/f[i],-(edge[i,:,0]-255.5)/f[i],np.ones(96)];r/=np.linalg.norm(r,axis=1,keepdims=True);D.append(r@Rot[i].T)
    ok=np.array([line(edge[i],f[i],q.get('least',.1),q['lim']) for i in range(V)]);ok&=(ok.mean(1)>=.15)[:,None]
    for g in np.unique(group):
        a=np.flatnonzero(group==g);v=[i for i in a if ok[i].any()];Q=np.eye(3)
        for _ in range(3 if v else 0):Q=base.level(np.concatenate([D[i][ok[i]]@Q.T for i in v]))@Q
        for i in a:
            x=Q@Rot[i][:,2];axis[i]=np.rad2deg(np.arctan2(x[0],x[2]));c=np.c_[(U-255.5)/f[i],np.zeros(96),np.ones(96)]@Rot[i].T@Q.T;pitch=c[48]/np.linalg.norm(c[48]);el=np.arcsin(pitch[1])
            r=np.c_[(U-255.5)/f[i],np.full(96,-np.tan(el)),np.ones(96)]@Rot[i].T@Q.T;t=np.sort(np.rad2deg(np.unwrap(np.arctan2(r[:,0],r[:,2])))*2);vis[i,np.arange(int(np.ceil(t[0])),int(np.floor(t[-1]))+1)%A]=1
        for i in v:
            d=D[i]@Q.T;t=np.rad2deg(np.unwrap(np.arctan2(d[:,0],d[:,2])))*2;e=np.rad2deg(np.arcsin(d[:,1]));o=np.argsort(t);t,e,k=t[o],e[o],ok[i][o].astype(float);b=np.arange(int(np.ceil(t[0])),int(np.floor(t[-1]))+1);y[i,b%A]=np.interp(b,t,e);m[i,b%A]=(np.interp(b,t,k)>.99)
    return y,m,np.maximum(vis,m),axis
def bend(rel,B):return rel-B*torch.sin(torch.deg2rad(rel))
def sunlight(logp,axis,group,sun,s,Bs=(0.,)):
    """Log likelihood of 720 headings of every group for every bend B, relative to no information. A photograph with the Sun at rel from its axis should answer rel - B sin(rel)."""
    dev=logp.device;p=torch.softmax(logp*s['hot'],1);t=torch.arange(720,device=dev)/2;out={int(g):torch.zeros(len(Bs),720,device=dev) for g in np.unique(group)}
    if s.get('soft',0)>0:   # extra error of the network, in degrees
        k=torch.arange(-6,7,device=dev)*360./BINS;w=torch.softmax(-.5*(k/s['soft'])**2,0);p=sum(torch.roll(p,j-6,1)*w[j] for j in range(13))
    for i,g in enumerate(group):
        rel=(sun-axis[i]-t+180)%360-180
        for b,B in enumerate(Bs):r=(bend(rel,B)%360)/360*BINS;a=r.floor().long()%BINS;c=r-r.floor();j=1-B*np.pi/180*torch.cos(torch.deg2rad(rel));out[int(g)][b]+=s['own']*torch.log((1-s['eps'])*((1-c)*p[i,a]+c*p[i,(a+1)%BINS])*j.clamp_min(.05)*BINS+s['eps'])
    return out
def first(B,y,m,v,group,q):
    """All positions and headings at once. B is a list of (h, w, dark) models of the edge, each (C,A). Returns for every group the log score (C,A), the tilt there, and what the second pass needs."""
    dev=B[0][0].device;T=lambda x:torch.as_tensor(x,dtype=torch.float32,device=dev);y,m,v=T(y),T(m),T(v);use=v.sum(1)>0;y,m,v=y[use],m[use],v[use];G=np.asarray(group)[use.cpu().numpy()];out=[];f=lambda x:torch.fft.rfft(x,dim=-1);inv=lambda x:torch.fft.irfft(x,n=A,dim=-1);M=[]
    for h,w,dark in B:
        t=[torch.cat(z,1) for z in zip(*[t for _,t in base.views(h,w,y,m,q['tau'])])];d=dark.clamp(q['pd'],1-q['pd']);D=torch.zeros_like(t[0]) if not q['kd'] else -2*q['kd']*torch.cat([inv(f(torch.log1p(-d[k:k+600]))[None]*f(m).conj()[:,None]+f(torch.log(d[k:k+600]))[None]*f((v-m).clamp_min(0)).conj()[:,None]) for k in range(0,len(d),600)],1);M.append((*t,D))
    K=2*int(round(1.5*q['psi']));dl=list(range(-K,K+1,2));p=1/q['big']**2
    for g in np.unique(G):
        ix=torch.as_tensor(np.flatnonzero(G==g),device=dev);X=[tuple(t[ix] for t in mod) for mod in M];c,b,BB,D=X[0];r=torch.ones_like(c);b1,B1=b,BB
        for it in range(q.get('iter',2)):
            S=(r[...,None]*B1).sum(0);t=(r[...,None]*b1).sum(0);k0,k1,k2=S[...,0]+p,S[...,1],S[...,2]+p;dt=k0*k2-k1*k1;x=(k2*t[...,0]-k1*t[...,1])/dt;z=(k0*t[...,1]-k1*t[...,0])/dt;J=None
            for c,b,BB,D in X:
                for o in (dl if len(ix)>1 else [0]):
                    cc,bb,Bo,Do=(torch.roll(u,-o,2) for u in (c,b,BB,D)) if o else (c,b,BB,D);u=q['a']*(cc-2*(x*bb[...,0]+z*bb[...,1])+x*x*Bo[...,0]+2*x*z*Bo[...,1]+z*z*Bo[...,2])+Do+(o/2/q['psi'])**2
                    if J is None:J=u.clone();b1,B1=bb.clone(),Bo.clone()
                    else:h1=u<J;J=torch.where(h1,u,J);b1=torch.where(h1[...,None],bb,b1);B1=torch.where(h1[...,None],Bo,B1)
            J=J-J.amin((1,2),keepdim=True);r=torch.sigmoid(.5*(q['cut']-J))
        out.append((int(g),torch.logaddexp(-.5*J,torch.full_like(J,-.5*q['cut'])).sum(0)-.5*p*(x*x+z*z),x,z,y[ix],m[ix],[t[3] for t in X]))
    return out
def fine(B,c,s,th,y,m,D,q,iters=4):
    """Second pass for hypotheses (position c, heading s, tilt th) of one group: column by column, with false columns, for every model of the edge. Returns costs (H,V) and tilts."""
    dev=th.device;V=len(y);m=m>0;H=len(c);ang=AZ.to(dev).float();Bs=torch.stack([torch.cos(ang),torch.sin(ang)],-1);K=int(round(3*q['psi'])) if V>1 else 0;eps=q['eps'];cols=m.any(0).nonzero()[:,0];p=1/q['tau']**2/q['a'];big=1/q['big']**2/q['a']
    if not len(cols):
        J=torch.stack([d[:,c,s].T for d in D]).amin(0)/2/q['a'];return J,th
    yy=y[:,cols];mm=m[:,cols].float()[None];us=[mm.expand(H,-1,-1) for _ in B]
    for it in range(iters):
        J=None;U=[None]*len(B)
        for k,(h,w0,_) in enumerate(B):
            Jk=None
            for o in range(-K,K+1):
                j=(cols[None]+s[:,None]+o)%A;hh=h[c[:,None],j];w=w0[c[:,None],j];b=Bs[j];b0,b1=b[:,None,:,0],b[:,None,:,1];r0=yy[None]-hh[:,None]-(b*th[:,None]).sum(-1)[:,None];W=us[k]*w[:,None]
                g0,g1=(W*r0*b0).sum(-1),(W*r0*b1).sum(-1);k0,k1,k2=(W*b0*b0).sum(-1)+p,(W*b0*b1).sum(-1),(W*b1*b1).sum(-1)+p;dt=k0*k2-k1*k1;f0,f1=(k2*g0-k1*g1)/dt,(k0*g1-k1*g0)/dt
                r=r0-f0[...,None]*b0-f1[...,None]*b1;n=torch.sqrt(w)[:,None]*torch.exp(-.5*r*r*w[:,None])*(1-eps)*.3989;cost=-(torch.log(n+eps/10)*mm).sum(-1)+.5*p*(f0*f0+f1*f1)+.5*(o/2/q['psi'])**2/q['a']+D[k][:,c,(s+o)%A].T/2/q['a'];un=n/(n+eps/10)*mm
                if Jk is None:Jk,Uk,A0,A1=cost,un,f0,f1
                else:t=cost<Jk;Jk=torch.where(t,cost,Jk);Uk=torch.where(t[...,None],un,Uk);A0=torch.where(t,f0,A0);A1=torch.where(t,f1,A1)
            U[k]=Uk
            if J is None:J,F0,F1=Jk,A0,A1
            else:t=Jk<J;J=torch.where(t,Jk,J);F0=torch.where(t,A0,F0);F1=torch.where(t,A1,F1)
        us=U;S=torch.sigmoid(q['a']*(J.amin(0,keepdim=True)-J)+.5*q['cut']);th=th+torch.stack([(S*F0).sum(1),(S*F1).sum(1)],-1)*p/(S.sum(1,keepdim=True)*p+big)
    return J,th
def second(G,B,sites,q,prior=None,weight=None,npos=24,nhead=6):
    """Score of every site, averaged over positions, headings of the groups and bends. prior[group] holds the log likelihood of 720 headings for every bend (nB,720), weight the log prior of the bends."""
    dev=G[0][1].device;P=len(G[0][1])//sites;nb=1 if prior is None else len(weight);pr=[torch.zeros(1,720,device=dev) if prior is None else prior[g[0]] for g in G];lw=torch.zeros(1,device=dev) if weight is None else weight
    tot=torch.logsumexp(torch.stack([sum(torch.logsumexp(g[1]+p[b][None],-1) for g,p in zip(G,pr))+lw[b] for b in range(nb)]),0);npos=min(npos,P);_,ix=tot.reshape(sites,P).topk(npos,1);cs=(ix+torch.arange(sites,device=dev)[:,None]*P).reshape(-1);out=lw[:,None].expand(nb,len(cs)).clone();info=[]
    for (g,L,x,z,yv,mv,D),p in zip(G,pr):
        l=L[cs]+torch.logsumexp(p+lw[:,None],0)[None];pk=torch.nn.functional.max_pool1d(torch.cat([l[:,-2:],l,l[:,:2]],1)[:,None],5,1)[:,0];_,s=torch.where(l>=pk,l,torch.full_like(l,-1e9)).topk(nhead,1);c=cs[:,None].expand(-1,nhead).reshape(-1);s=s.reshape(-1);J,th=fine(B,c,s,torch.stack([x[c,s],z[c,s]],-1),yv,mv,D,q)
        e=torch.logaddexp(-q['a']*(J-J.amin(0,keepdim=True)),torch.full_like(J,-.5*q['cut'])).sum(1)-.5*(th*th).sum(-1)/q['big']**2;e=(e[None]+p[:,s]).reshape(nb,len(cs),nhead);out=out+torch.logsumexp(e,2);info.append((s.reshape(len(cs),nhead),e,len(yv)))
    o=torch.logsumexp(out,0).reshape(sites,npos);best=o.argmax(1)+torch.arange(sites,device=dev)*npos;b=out[:,best].argmax(0);s,e,_=max(info,key=lambda t:t[2]);k=e[b,best].argmax(1);return torch.logsumexp(o,1)-np.log(P),dict(position=(cs[best]%P).cpu().numpy(),heading=(s[best,k].float()/2).cpu().numpy(),bend=b.cpu().numpy())
