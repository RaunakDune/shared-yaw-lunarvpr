"""The matcher of ../flat_sites with a prior on the heading of every linked group of views, taken from the Sun. Without a prior the scores are those of flat_sites/locate.py."""
import os,sys,json
from pathlib import Path
SUN=Path(__file__).resolve().parent;FLAT=Path(os.environ.get('FLAT',SUN.parent/'flat_sites')).resolve();sys.path.insert(0,str(FLAT))
import numpy as np,torch
import locate as base
from near import *
from locate import level,line,scores,fine
BINS=72
def stitch(edge,f,Rot,group,least=.1):
    """flat_sites.stitch, which also returns the azimuth in degrees of every camera axis in the leveled frame of its group."""
    V=len(edge);f=np.broadcast_to(np.asarray(f,float),V);u=18+5*np.arange(96);y=np.zeros((V,A));m=np.zeros((V,A));D=[];axis=np.zeros(V)
    for i in range(V):r=np.c_[(u-255.5)/f[i],-(edge[i,:,0]-255.5)/f[i],np.ones(96)];r/=np.linalg.norm(r,axis=1,keepdims=True);D.append(r@Rot[i].T)
    ok=np.array([line(edge[i],f[i],least) for i in range(V)]);ok&=(ok.mean(1)>=.15)[:,None]
    for g in np.unique(group):
        a=np.flatnonzero(group==g);v=[i for i in a if ok[i].any()];Q=np.eye(3)
        for _ in range(3 if v else 0):Q=level(np.concatenate([D[i][ok[i]]@Q.T for i in v]))@Q
        for i in a:x=Q@Rot[i][:,2];axis[i]=np.rad2deg(np.arctan2(x[0],x[2]))
        for i in v:
            d=D[i]@Q.T;t=np.rad2deg(np.unwrap(np.arctan2(d[:,0],d[:,2])))*2;e=np.rad2deg(np.arcsin(d[:,1]));o=np.argsort(t);t,e,k=t[o],e[o],ok[i][o].astype(float);b=np.arange(int(np.ceil(t[0])),int(np.floor(t[-1]))+1);y[i,b%A]=np.interp(b,t,e);m[i,b%A]=(np.interp(b,t,k)>.99)
    return y,m,group,axis
def sunlight(logp,axis,group,sun,s):
    """Log prior of 720 headings of every group, 0 for no information. logp (V,72) is the network output for relative azimuth 0, 5, ... degrees, sun the azimuth of the Sun.
    s: hot temperature, eps share of photographs without information, own weight of photographs that share a mistake, w weight against the terrain"""
    p=np.exp(logp*s['hot']);p/=p.sum(1,keepdims=True);t=np.arange(720)/2;out={}
    for g in np.unique(group):
        l=np.zeros(720)
        for i in np.flatnonzero(group==g):
            r=((sun-axis[i]-t)%360)/360*BINS;a=np.floor(r).astype(int)%BINS;c=r-np.floor(r);l+=np.log((1-s['eps'])*((1-c)*p[i,a]+c*p[i,(a+1)%BINS])*BINS+s['eps'])
        l*=s['own'];l-=np.logaddexp.reduce(l)-np.log(720);out[int(g)]=s.get('w',1.)*l
    return out
def exact(axis,group,yaw,sd=1.):
    """Prior from the true headings of a simulation."""
    t=np.arange(720)/2;out={}
    for g in np.unique(group):
        i=np.flatnonzero(group==g);a=np.deg2rad(yaw[i]-axis[i]);c=np.rad2deg(np.arctan2(np.sin(a).mean(),np.cos(a).mean()));l=-.5*(((t-c+180)%360-180)/sd)**2;l=np.logaddexp(l,-14.);out[int(g)]=l-np.logaddexp.reduce(l)+np.log(720)
    return out
def second(G,ids,P,sites,q,prior,npos=24,nhead=4):
    """What locate does after its first pass, with log prior[group][heading] added."""
    dev=G[0][0].device;pr=[None if prior is None else torch.as_tensor(prior[g],dtype=torch.float32,device=dev) for g in ids]
    LL=[g[0] if r is None else g[0]+r[None] for g,r in zip(G,pr)];tot=sum(torch.logsumexp(l,-1) for l in LL);npos=min(npos,P);_,ix=tot.reshape(sites,P).topk(npos,1);cs=(ix+torch.arange(sites,device=dev)[:,None]*P).reshape(-1);out=torch.zeros(len(cs),device=dev);info=[]
    for (L,x,z,yv,mv),LP,r in zip(G,LL,pr):
        l=LP[cs];pk=torch.nn.functional.max_pool1d(torch.cat([l[:,-2:],l,l[:,:2]],1)[:,None],5,1)[:,0];_,s=torch.where(l>=pk,l,torch.full_like(l,-1e9)).topk(nhead,1);c=cs[:,None].expand(-1,nhead).reshape(-1);s=s.reshape(-1);J,th,use=fine(second.h,second.d,c,s,torch.stack([x[c,s],z[c,s]],-1),yv,mv,q)
        e=torch.logaddexp(-q['a']*(J-J.amin(0,keepdim=True)),torch.full_like(J,-.5*q['cut'])).sum(1)-.5*(th*th).sum(-1)/q['big']**2
        if r is not None:e=e+r[s]
        e=e.reshape(len(cs),nhead);out+=torch.logsumexp(e,1);i=e.argmax(1)+torch.arange(len(cs),device=dev)*nhead;info.append((s[i],use[i],len(yv)))
    o=out.reshape(sites,npos);b=o.argmax(1)+torch.arange(sites,device=dev)*npos;main=max(info,key=lambda t:t[2]);return torch.logsumexp(o,1)-np.log(P),dict(position=(cs[b]%P).cpu().numpy(),heading=(main[0][b]/2).cpu().numpy(),used=main[1][b].cpu().numpy())
def locate(h,d,y,m,group,q,sites,priors):
    """Scores of every site under each prior in the list (None for no Sun), from one first pass."""
    G=scores(h,d,y,m,group,q);dev=h.device
    if not G:return [(torch.zeros(sites,device=dev),None) for _ in priors]
    ids=np.unique(np.asarray(group)[np.asarray(m).sum(1)>0]);second.h,second.d=h,d;return [second(G,ids,len(h)//sites,sites,q,p) for p in priors]
def cut(n,rng,most=6):
    """Break a sweep into one to six runs of neighboring photographs at random places. Flat Apollo 11 and 12 film has one to six linked groups."""
    k=int(rng.integers(1,most+1));k=min(k,n);c=np.sort(rng.choice(np.arange(1,n),k-1,replace=False));return np.searchsorted(c,np.arange(n),side='right')
def sparse(group,reg,j):return cut(len(group),np.random.default_rng(640000+100*int(reg)+j))*100+np.asarray(group)
