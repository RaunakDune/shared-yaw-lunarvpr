"""Cross-panorama landmark discovery from unordered bearing observations."""
import sys,json,hashlib,csv
from pathlib import Path
from contextlib import chdir
import numpy as np
sys.path.insert(0,str(Path('../continuous').resolve()))
from geo_fit import Scene,logits,marginal,e,b,angles
from continuous_fit import fit
from prepare import shared,archived,axes,bank,M,opt,projected

def inputs(m,split):
    with chdir('../continuous'):s=Scene(m,split)
    # Use the old split but erase component identity and ordering.
    ids=np.flatnonzero(s.train)
    ids=ids[np.lexsort(s.raw[ids,2:].T[::-1])]
    rows=s.raw[ids,2:]
    lookup={tuple(x):k for k,x in enumerate(rows)}
    assert len(lookup)==len(ids)
    if m>=15:
        with chdir('../adjustment'):groups=opt.load(m)[0]
        links=archived(m,groups)
    else:
        step=5 if m//2%2 else 2
        _,q=M.g.synthetic(m,step)
        truth=np.load(f'../panorama/pset{m}.npz')['truth']
        frames=axes(m)
        nodes=[];clouds=[]
        for j in range(12):
            _,P,C,T,_=M.synth(m,j,q[j:j+1],step)
            dx,dz=truth[j,0,5:7]
            A=frames[j]
            center=np.array([dx,1737400+bank['h'+str(m)][j,0],dz])@A
            for start,stop in ([(0,6),(6,12)] if split else [(0,12)]):
                nodes.append((center,A,C[start:stop],T[start:stop],bank['q'+str(m)][j]*.0001))
                clouds.append(P@A+center)
        links=shared(nodes,clouds,m,split)
    edges=set()
    for (u,v),data in links.items():
        for r in data:
            a=lookup.get((u,int(r[0]),*r[2:5]))
            c=lookup.get((v,int(r[1]),*r[5:]))
            if a is not None and c is not None:edges.add(tuple(sorted((a,c))))
    edges=np.array(sorted(edges)).T
    assert len(np.unique(edges))==len(ids)
    z=marginal(s.U)
    order=np.argsort(-z,axis=1)
    s.offsets=s.U.reshape(len(z),-1,5).argmax(-1)
    obs=[s.observations(y) for y in order[:,:2].T]
    return s,ids,edges,z,obs

def proposals(x,node):
    # Project depth quantiles into every other panorama. Use the mean pivot
    # for shortlisting and individual camera centers in the likelihood.
    n=len(x)
    points=x[:,None,:3]+x[:,None,3:6]*x[:,6:11:2,None]
    keys=[]
    for j in np.unique(node):
        dst=np.flatnonzero(node==j)
        src=np.flatnonzero(node!=j)
        center=x[dst,:3].mean(0)
        d=x[dst,3:6].T
        for start in range(0,len(src),384):
            a=src[start:start+384]
            v=points[a].reshape(-1,3)-center
            sim=(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8))@d
            k=sim.argmax(1)
            ok=sim[np.arange(len(k)),k]>np.cos(.055)
            u,w=np.repeat(a,3)[ok],dst[k[ok]]
            keys.append(np.minimum(u,w)*n+np.maximum(u,w))
    return np.unique(np.concatenate(keys))

def corrected(x,node,cam,T,W):
    y=x.copy()
    y[:,:3]+=T[node]
    y[:,3:6]=b.world(b.exp(-W),cam,x[:,3:6])
    return y

def evidence(x,i,j,sigma):
    # Test both DEM projections and the closest positive points on the rays.
    a=x[i];c=x[j];u=a[:,3:6];v=c[:,3:6]
    h=c[:,:3]-a[:,:3]
    dot=lambda y,z:np.einsum('ij,ij->i',y,z)
    uv=dot(u,v);hu=dot(h,u);hv=dot(h,v)
    d=(hu-uv*hv)/np.maximum(1-uv**2,1e-10)
    f=d*uv-hv
    def loss(y,p):
        r=np.maximum(np.linalg.norm(p,axis=1),.01)
        err=p/r[:,None]-y[:,3:6]
        spread=.65+np.log(y[:,10]/y[:,6])
        return dot(err,err)/sigma**2+(np.log(r/y[:,8])/spread)**2
    def cost(p):return loss(a,p)+loss(c,p-h)
    val=np.where((d>0)&(f>0),cost((u*d[:,None]+h+v*f[:,None])*.5),1e6)
    for k in (6,8,10):
        val=np.minimum(val,np.minimum(cost(u*a[:,k,None]),cost(h+v*c[:,k,None])))
    return np.sqrt((.2+.8*a[:,11])*(.2+.8*c[:,11]))/(1+val)**2

def probabilities(x,node,pair,prior,h):
    sigma,bonus,gate=h
    i,j=pair
    w=evidence(x,i,j,sigma)*np.where(prior,bonus,1.)
    # Local categorical distributions include a null outcome in each view.
    n=len(x)
    a=i+n*node[j];c=j+n*node[i]
    den=.15+np.bincount(np.r_[a,c],np.r_[w,w])
    return w/np.sqrt(den[a]*den[c])

def cluster(node,pair,prob,gate):
    # MAP-like agglomeration with one detection per panorama per landmark.
    label=np.arange(len(node))
    members={i:[i] for i in range(len(node))}
    seen=[{v} for v in node]
    for k in np.argsort(-prob,kind='stable'):
        if prob[k]<gate:break
        a,c=label[pair[:,k]]
        if a==c or not seen[a].isdisjoint(seen[c]):continue
        if len(members[a])<len(members[c]):a,c=c,a
        label[members[c]]=a
        members[a].extend(members.pop(c))
        seen[a].update(seen[c])
    return label

def adjust(x,node,cam,label,K,F):
    ids=np.flatnonzero(np.bincount(label)[label]>1)
    T=np.zeros((K,3));W=np.zeros((F,3))
    if not len(ids):return T,W,np.empty((0,3))
    ids=ids[np.argsort(label[ids],kind='stable')]
    t=np.unique(label[ids],return_inverse=True)[1].ravel()
    P,dt,dw,*_=fit(x[ids],t,node[ids],cam[ids],steps=8)
    T[:len(dt)]=dt;W[:len(dw)]=dw
    return T,W,P

def infer(x,alt,node,cam,edges,K,F,h,mode='joint'):
    n=len(x)
    raw=edges[0]*n+edges[1]
    use_raw=mode!='geometry'
    keys=raw if use_raw else np.empty(0,int)
    T=np.zeros((K,3));W=np.zeros((F,3))
    history=[]
    for step in range(1 if mode=='static' else 3):
        y=corrected(x,node,cam,T,W)
        if mode!='links':keys=np.union1d(keys,proposals(y,node))
        pair=np.array(np.divmod(keys,n))
        prior=np.isin(keys,raw)&use_raw
        prob=probabilities(y,node,pair,prior,h)
        label=cluster(node,pair,prob,h[2])
        history.append(label)
        if mode!='static':T,W,P=adjust(x,node,cam,label,K,F)
        else:P=np.empty((0,3))
    y=corrected(x,node,cam,T,W)
    # Re-query both hypotheses against the same corrected neighbors.
    # Neither focus pose gets its own fitted correction.
    scores=np.zeros((K,2))
    for j in np.unique(node):
        a=np.flatnonzero(node==j)
        other=np.flatnonzero(node!=j)
        relevant=raw[(node[edges[0]]==j)|(node[edges[1]]==j)] if use_raw else np.empty(0,int)
        for col,trial in enumerate((x,alt)):
            z=y.copy();z[a]=trial[a]
            keys2=relevant
            if mode!='links':
                # Only propose from the query for this directional score.
                p=z[a,None,:3]+z[a,None,3:6]*z[a,6:11:2,None]
                new=[]
                for l in np.unique(node[other]):
                    dst=np.flatnonzero(node==l)
                    v=p.reshape(-1,3)-z[dst,:3].mean(0)
                    sim=(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8))@z[dst,3:6].T
                    k=sim.argmax(1)
                    ok=sim[np.arange(len(k)),k]>np.cos(.055)
                    u,w=np.repeat(a,3)[ok],dst[k[ok]]
                    new.append(np.minimum(u,w)*n+np.maximum(u,w))
                keys2=np.union1d(keys2,np.concatenate(new))
            ij=np.array(np.divmod(keys2,n))
            q=probabilities(z,node,ij,np.isin(keys2,relevant),h)
            strength=np.zeros(n)
            np.maximum.at(strength,ij.ravel(),np.tile(q,2))
            scores[j,col]=strength[a].mean()
    return dict(delta=scores[:,0]-scores[:,1],T=T,W=W,P=P,label=label,history=np.array(history),
                pair=pair,prob=prob,prior=prior)
