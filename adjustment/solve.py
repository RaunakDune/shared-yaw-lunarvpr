"""Max-sum pose inference over a shared observer position and per-frame rotations."""
import numpy as np
from pathlib import Path
from bias import inputs

prior=np.log([.5,.125,.125,.125,.125])
def rotations(P):
    y,q,r=np.moveaxis(np.deg2rad(P),-1,0)
    a,b=np.sin(y),np.cos(y)
    c,d=np.sin(q),np.cos(q)
    u,v=np.sin(r),np.cos(r)
    return np.stack([b*v-a*c*u,d*u,-a*v-b*c*u,
                     -b*u-a*c*v,d*v,a*u-b*c*v,a*d,c,b*d],-1).reshape(*P.shape[:-1],3,3)

def relations(R,links):
    # Corresponding row rays satisfy ray_i @ Lij = ray_j, hence Ri = Lij @ Rj.
    pairs={}
    for i,L in links.items():
        x=R[i].reshape(*R[i].shape[:-2],9)
        y=(L@R[i+1]).reshape(x.shape)
        pairs[i]=np.maximum(0,3-x@y.swapaxes(-1,-2))
    return pairs

def path(unary,cost,lam,width):
    # All station/offset hypotheses are solved simultaneously.
    z=unary[0]
    back=[]
    scale=2-2*np.cos(np.deg2rad(width))
    for j,u in enumerate(unary[1:]):
        if j in cost and lam:
            a=z[...,None]-lam*cost[j]/(cost[j]+scale)
            back.append(a.argmax(-2))
            z=a.max(-2)+u
        else:
            back.append(z.argmax(-1)[...,None])
            z=z.max(-1,keepdims=True)+u
    idx=[z.argmax(-1)]
    for b in reversed(back):
        idx.append(b[...,0] if b.shape[-1]==1 else np.take_along_axis(b,idx[-1][...,None],axis=-1)[...,0])
    return z.max(-1),np.stack(idx[::-1])

def terrain(P,E,f,T):
    # Recompute the DEM correspondence after each adjustment to the rotation.
    # Shapes: frame, station-offset, pose, detector column.
    R=rotations(P)
    u=np.broadcast_to(np.arange(96)*5+18-255.5,(len(E),96))
    ray=np.stack([u,255.5-E[...,0],np.broadcast_to(f[:,None],u.shape)],2)
    ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
    v=ray[:,None,None]@R
    az=np.arctan2(v[...,0],v[...,2])*(1800/np.pi)
    ix=np.floor(az).astype(int)
    t=az-ix
    j=np.arange(len(T))[None,:,None,None]
    h=T[j,ix%3600]*(1-t)+T[j,(ix+1)%3600]*t
    e=h-np.rad2deg(np.arcsin(v[...,1].clip(-1,1)))
    w=E[:,None,None,:,1]
    w4=w[...,4:]*w[...,:-4]
    sim=(w*(.65/(1+e**2/.0625)+.35/(1+e**2/.64))).sum(-1)/(1e-6+w.sum(-1))
    shape=(w4/(1+(e[...,4:]-e[...,:-4])**2/.04)).sum(-1)/(1e-6+w4.sum(-1))
    z=32*(.75*sim+.25*shape)-.5*((P[...,1]+12)/9)**2-.5*(P[...,2]/6)**2
    z[E[:,:,1].mean(1)<.1]=0
    return z,R

def refine(P,E,f,T,links,lam,width):
    # Two local max-sum passes, including the previous solution.
    shifts=np.r_[np.zeros((1,3)),np.eye(3),-np.eye(3)]
    for step in [.25,.125]:
        trial=P[:,:,None,:]+step*shifts
        trial[...,1]=trial[...,1].clip(-32,18)
        trial[...,2]=trial[...,2].clip(-24,24)
        z,R=terrain(trial,E,f,T)
        best,k=path(z,relations(R,links),lam,width)
        P=np.take_along_axis(trial,k[...,None,None],axis=2)[:,:,0,:]
    return best,P

def load(m):
    groups,E,f,L,T=inputs(m)
    Z=np.load(f'strata{m}.npz')['links']
    sets={'all':L,'upper':Z[Z[:,0]==0,1:],'lower':Z[Z[:,0]==1,1:]}
    d=np.load(f'proposals{m}.npz')
    A=d['values']/np.array([500,2,500,500])
    bank=d['bank']
    assert np.allclose(bank[:,0],T,atol=.001)
    # Match the sigma-one circular blur in the original solver.
    w=np.exp(-np.arange(-4,5)**2/2)
    T=sum(h*np.roll(bank,i,axis=-1) for i,h in zip(range(-4,5),w/w.sum()))
    return groups,E,f,sets,A,T.reshape(-1,3600)

def edges(ids,L,ok):
    pairs={(int(v[0]),int(v[1])):v[4:].reshape(3,3) for v in L}
    out={}
    for i,(a,b) in enumerate(zip(ids,ids[1:])):
        if not (ok[i] and ok[i+1]):continue
        if (a,b) in pairs:out[i]=pairs[a,b]
        elif (b,a) in pairs:out[i]=pairs[b,a].T
    return out

def solve_group(data,ids,settings,local=True):
    groups,E,f,sets,A,T=data
    n=len(ids)
    z=A[ids].reshape(n,-1,48,4)
    ok=E[ids,:,1].mean(1)>=.1
    u=z[...,0].copy()
    u[~ok]=0
    P=z[...,1:]
    R=rotations(P)
    scores={};poses={};counts={}
    for region,grid in settings.items():
        links=edges(ids,sets.get(region,[]),ok)
        cost=relations(R,links)
        counts[region]=len(links)
        for lam,width in grid:
            key=f'{region}_{lam}_{width}'
            b,k=path(u,cost,lam,width)
            out=np.take_along_axis(P,k[...,None,None],axis=2)[:,:,0]
            if local:
                b,out=refine(out,E[ids],f[ids],T,links,lam,width)
            scores[key]=b.reshape(-1,5)
            poses[key]=out.reshape(n,-1,5,3)
    return scores,poses,counts

def logits(z):
    return (z+prior).max(-1)
