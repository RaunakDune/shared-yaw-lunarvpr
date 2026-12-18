"""Build pose proposals and feature tracks. Run from continuous/."""
import sys,json,hashlib
from contextlib import chdir
from pathlib import Path
with chdir('../geograph'):
    sys.path.insert(0,str(Path.cwd()))
    from data import *
    from data import projected
cfg=json.load(open('../geograph/config.json'))

def shared(nodes,clouds,m,split):
    # Sample recurring physical landmarks and perturb each observation only once.
    rng=np.random.default_rng(3077+m+100*split)
    n=len(nodes)
    P=np.unique(np.concatenate(clouds),axis=0)
    views=[]
    for node in nodes:
        ok,idx,x=projected(P,node)
        views.append((ok,idx,b.unit(x+rng.normal(0,.003,x.shape))))
    centers=np.array([s[0] for s in nodes])
    L=np.linalg.norm(centers[:,None]-centers[None],axis=-1)
    pairs=set()
    for i in range(n):
        for j in np.argsort(L[i]+1e9*(np.arange(n)==i))[:3]:
            pairs.add(tuple(sorted((i,int(j)))))
    priority=rng.random(len(P))
    links={}
    for i,j in sorted(pairs):
        a,c,x=views[i];d,h,y=views[j]
        k=np.flatnonzero(a&d)
        k=k[np.argsort(priority[k]+.015*rng.random(len(k)))[:48]]
        if len(k)<8:continue
        dst=k.copy()
        if rng.random()<.75:
            bad=rng.random(len(k))<rng.uniform(.05,.4)
            dst[bad]=dst[bad][::-1]
        links[i,j]=np.c_[c[k],h[dst],x[k],y[dst]]
    for _ in range(n):
        i,j=sorted(map(int,rng.choice(n,2,replace=False)))
        if (i,j) in links:continue
        x=b.unit(np.c_[rng.uniform(-.31,.31,(18,2)),np.ones(18)])
        y=x@b.exp(rng.normal(0,.09,3))
        if rng.random()<.5:y=y[::-1]
        links[i,j]=np.c_[np.full(18,rng.integers(len(nodes[i][2]))),
                         np.full(18,rng.integers(len(nodes[j][2]))),x,y]
    return links

def tracks(links,seed):
    # Connected components of exact (panorama, frame, bearing) observations.
    # Reject entire conflicting components rather than splitting across folds.
    root={};obs={};pairs=[]
    def find(a):
        root.setdefault(a,a)
        while root[a]!=a:
            root[a]=root[root[a]]
            a=root[a]
        return a
    for (i,j),arr in sorted(links.items()):
        for r in arr:
            a=(i,int(r[0]),*r[2:5]);z=(j,int(r[1]),*r[5:])
            root[find(a)]=find(z)
            pairs.append((a,z,r))
    for a in root:obs.setdefault(find(a),[]).append(a)
    ok=[k for k,v in obs.items() if len(set(a[:2] for a in v))==len(v)]
    order=np.random.default_rng(seed).permutation(len(ok))
    test={ok[k] for k in order[::5]}
    ids={k:l for l,k in enumerate(ok)}
    train={}
    for a,z,r in pairs:
        u=find(a)
        if u in ids and u not in test:train.setdefault((a[0],z[0]),[]).append(r)
    table=np.array([[ids[k],int(k in test),*a] for k in ok for a in obs[k]])
    return table,{k:np.stack(v) for k,v in train.items()},len(obs)-len(ok)

def cache_file(m,split):
    return Path(f'work/input{m}_{int(split)}.npz')

def create(m,split=False):
    with chdir('../adjustment'):data=opt.load(m)
    groups=data[0]
    env,q,step=M.maps(m)
    if m>=15:
        archive=np.load(f'../pivot_ba/tracks{m}.npz')
        assert archive['pixels']==np.load(f'../spectral/links{m}.npz')['pixels']
        assert not split
    else:
        truth=np.load(f'../panorama/pset{m}.npz')['truth']
        frames=axes(m)
        nodes=[];clouds=[]
    states=[];U=[]
    for j,ids in enumerate(groups):
        if m<8:
            obs,P,C,T,_=M.synth(m,j,q[j:j+1],step)
            dx,dz=truth[j,0,5:7]
            A=frames[j]
            center=np.array([dx,1737400+bank['h'+str(m)][j,0],dz])@A
        else:obs=archive[f'arr_{j}']
        for start,stop in ([(0,6),(6,12)] if split else [(0,len(ids))]):
            tr=base.split(obs,j)[0]
            if split:tr=subset(tr,start,stop)
            R,r,v,Q,z=initial(data,ids[start:stop],tr)
            states.append((Q,r));U.append(unary(v,stop-start,cfg['beta']))
            if m<8:
                nodes.append((center,A,C[start:stop],T[start:stop],bank['q'+str(m)][j]*.0001))
                clouds.append(P@A+center)
    links=archived(m,groups) if m>=15 else shared(nodes,clouds,m,split)
    table,train,rejected=tracks(links,91670+m)
    E=aggregate(m,env,states,train)
    U=np.stack(U)
    Z=beliefs(U,E,cfg['weight'])[0]
    S=beliefs(U,E,cfg['weight'],single=True)[0]
    A,X=poses(m)
    data0=dict(U=U,Z=Z,S=S,table=table,conflicts=rejected,edges=len(E))
    for i,(Q,r) in enumerate(states):
        t=table[table[:,2]==i]
        if not len(t):continue
        c,d,ranges,mass=project(m,env,A,X,Q,r,t[:,3].astype(int),t[:,4:])
        data0['p'+str(i)]=np.concatenate([c,d,ranges,mass[:,:,None]],2)
    if m<8:
        data0['truthC']=np.stack([center for center,*_ in nodes])
        data0['truthD']=np.stack([t@a for center,a,c,t,f in nodes])
    data0['centers']=X
    data0['y']=np.repeat(p.labels(m,groups),2 if split else 1)
    file=cache_file(m,split)
    file.parent.mkdir(exist_ok=True)
    np.savez(file,**data0)
    print('prepared',m,split,len(train),len(table),rejected,flush=True)
if __name__=='__main__':
    for s in [False,True]:
        for m in [0,2,4,6]:create(m,s)
