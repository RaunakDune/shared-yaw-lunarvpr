"""A 384-component, training-free cosine matcher for horizon strips."""
import numpy as np

def encode(y):
    x=np.linspace(-1,1,96)
    v=y-y.mean(-1,keepdims=True)
    v-=((v@x)/(x@x))[...,None]*x
    pad=np.pad(v,[(0,0)]*(v.ndim-1)+[(12,12)],mode='reflect')
    parts=[v]+[pad[...,12+r:108+r]-pad[...,12-r:108-r] for r in (2,6,12)]
    # Contrast normalization per band with a small floor for flat profiles.
    return np.concatenate([a/np.sqrt((a*a).sum(-1,keepdims=True)+.25) for a in parts],-1).astype('f')*.5

def match(edge,focals,T):
    u=np.arange(96)*5+18-255.5
    scores=np.zeros((len(edge),len(T)))
    for f in np.unique(focals):
        idx=np.flatnonzero(focals==f)
        q=[]
        for y,w in edge[idx].transpose(0,2,1):
            ok=w>.2
            row=np.interp(u,u[ok],y[ok]) if ok.sum()>=8 else np.zeros_like(u)
            q.append(np.rad2deg(np.arctan((255.5-row)/f)))
        obs=encode(np.array(q))
        # Approximate level camera, all half-degree headings, no pose solver.
        bearing=(5*np.arange(720)[:,None]+10*np.rad2deg(np.arctan(u/f)))%3600
        b=np.floor(bearing).astype(int)
        a=bearing-b
        templates=T[:,b]*(1-a)+T[:,(b+1)%3600]*a
        vec=encode(templates*np.sqrt(1+(u/f)**2))
        scores[idx]=(obs@vec.reshape(-1,384).T).reshape(len(idx),len(T),720).max(2)
    return scores
