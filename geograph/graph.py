"""Discrete geographic pose graph. Unit bearings use row-vector conventions."""
import numpy as np
import sys
from contextlib import chdir
from pathlib import Path
with chdir('../metric'):
    sys.path.insert(0,str(Path.cwd()))
    import model as M
from model import b,base,opt,e,p,bank,initial

def axes(m):
    lat,lon=np.deg2rad(bank['ll'+str(m)]).T
    u=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
    east=np.stack([-np.sin(lon),np.cos(lon),np.zeros_like(lon)],1)
    frame=np.stack([east,u,np.cross(u,east)],1)
    return frame

def poses(m):
    A=axes(m)
    X=A[:,None,1,:]*(1737400+bank['h'+str(m)])[...,None]
    X=X+M.offset[None,:,0,None]*A[:,None,0,:]+M.offset[None,:,1,None]*A[:,None,2,:]
    return np.repeat(A,5,axis=0),X.reshape(-1,3)

def project(m,env,A,X,rot,r,cam,rays):
    # Evaluate each assignment's rays, pivot center and conditional first-hit masses.
    Q=rot[cam].transpose(1,0,2,3)
    d=np.einsum('ti,ktij->ktj',rays,Q)
    C=X[:,None]+r*(b.unit(Q[:,:,2]*[1,0,1])@A)
    W,cos=M.hits(env,d,.014)
    # Compact deterministic quadrature at five conditional depth quantiles.
    mass=W.sum(2)
    cdf=W.cumsum(2)
    idx=np.stack([(cdf<(mass*q)[...,None]).sum(2) for q in (.1,.3,.5,.7,.9)],-1)
    ranges=M.distances(m)[idx.clip(0,W.shape[-1]-1)]/np.maximum(cos[...,None],.1)
    return C,d@A,ranges,mass

def directed(U,V):
    # Project one sampled landmark to the other camera. All arrays span candidate pairs.
    C,x,r,w=U
    B,y,_,v=V
    T=C[:,None]-B[None]
    t2=(T*T).sum(-1)
    a=np.einsum('ijtk,itk->ijt',T,x)
    c=np.einsum('ijtk,jtk->ijt',T,y)
    d=np.einsum('itk,jtk->ijt',x,y).clip(-1,1)
    z=np.zeros_like(d)
    for R in np.moveaxis(r,-1,0):
        h=R[:,None]
        dot=(c+h*d)/np.sqrt(np.maximum(1e-12,t2+h*(2*a+h)))
        err=np.maximum(0,2-2*dot)
        z+=.7/(1+err/.018**2)+.3/(1+err/.07**2)
    return z*w[:,None]/r.shape[-1]

def factors(U,V):
    x,y=U[1],V[1]
    f=directed(U,V)
    rev=directed(V,U).transpose(1,0,2)
    both=np.sqrt(np.maximum(0,f*rev))
    err=2-2*np.einsum('itk,jtk->ijt',x,y).clip(-1,1)
    inf=1/(1+err/.035**2)
    # Edge-level contamination: very poor overlaps approach a constant potential.
    def robust(a):return np.log1p(a.mean(-1)/.04)
    return np.stack([robust(both),robust((f+rev)/2),robust(inf)])

def aggregate(m,env,states,obs):
    A,X=poses(m)
    edges={}
    rng=np.random.default_rng(9230+m)
    for (i,j),rows in sorted(obs.items()):
        if not len(rows):continue
        # Equal per-edge cap keeps repeated exposures from dominating the graph.
        a=rows[rng.permutation(len(rows))[:48]]
        U=project(m,env,A,X,*states[i],a[:,0].astype(int),a[:,2:5])
        V=project(m,env,A,X,*states[j],a[:,1].astype(int),a[:,5:8])
        edges[i,j]=factors(U,V)
    return edges

def normalize(x):
    z=np.exp(x-x.max(-1,keepdims=True))
    return z/z.sum(-1,keepdims=True)

def beliefs(unary,edges,weight,kind=0,single=False):
    # Damped sum-product on directed edges. Remove the return message each update.
    if not edges or not weight:return unary.copy(),0,0.
    ij=np.array(list(edges))
    src,dst=np.r_[ij,ij[:,::-1]].T
    h=len(ij)
    logpot=np.stack([a[kind] for a in edges.values()])*weight
    K=np.exp(logpot-logpot.max((1,2),keepdims=True))
    K=np.concatenate([K,K.transpose(0,2,1)])
    msg=np.full((2*h,unary.shape[1]),1/unary.shape[1])
    def combine():
        out=unary.copy()
        np.add.at(out,dst,np.log(msg))
        return out
    for k in range(1,101):
        cavity=combine()[src]-np.log(np.roll(msg,h,0))
        new=(normalize(cavity)[:,None]@K)[:,0]
        new/=new.sum(1,keepdims=True)
        err=np.max(abs(msg-new))
        msg=new if single else .5*(new+msg)
        if single or err<1e-9:break
    return combine(),k,err

def marginal(logp):
    return np.logaddexp.reduce(logp.reshape(len(logp),-1,5),axis=2)

def unary(v,n,beta):
    # Match the prior pivot score exactly after summing out the five offsets.
    a=(v.reshape(-1,5)+opt.prior)/np.sqrt(n)
    return (beta*a.max(1,keepdims=True)+np.log(normalize(beta*a))).ravel()

def shuffled(edges,n,m):
    pi=np.random.default_rng(7921+m).permutation(n)
    return {(pi[i],pi[j]):a for (i,j),a in edges.items()}
