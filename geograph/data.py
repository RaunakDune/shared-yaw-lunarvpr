"""Build independent unary proposals and image-only edge observations."""
from graph import *

def archived(m,groups):
    match=np.load('../multibase/overlap.npz')[str(m)]
    keys={int(frame):(j,k) for j,ids in enumerate(groups) for k,frame in enumerate(ids)}
    links={}
    for r in match:
        i,a=keys[int(r[0])];j,c=keys[int(r[1])]
        assert i!=j
        t=np.r_[a,c,r[2:]]
        if j<i:i,j,t=j,i,np.r_[c,a,r[5:],r[2:5]]
        links.setdefault((i,j),[]).append(t)
    return {k:np.stack(v) for k,v in links.items()}

def subset(obs,first,stop):
    a=obs[(obs[:,0]>=first)&(obs[:,0]<stop)].copy()
    a[:,0]-=first
    t=a[:,1].astype(int)
    a=a[np.bincount(t)[t]>=2]
    a[:,1]=np.unique(a[:,1],return_inverse=True)[1]
    return a

def projected(points,node):
    center,A,C,R,F=node
    pos=(points-center)@A.T
    # Exclude points above the perturbed query silhouette. This is an approximate
    # visibility filter, not a second rendering of hidden surfaces.
    az=(np.arctan2(pos[:,0],pos[:,2])*360/np.pi).round().astype(int)%720
    el=np.arctan2(pos[:,1],np.hypot(pos[:,0],pos[:,2]))
    visible=(el<F[az,-1]+.018)&(np.linalg.norm(pos,axis=1)<32500)
    d=b.unit(pos[None]-C[:,None])@R.transpose(0,2,1)
    s=np.max(abs(d[:,:,:2]),2)/np.maximum(.001,d[:,:,2])
    j=s.argmin(0)
    k=np.arange(len(points))
    return visible&(s[j,k]<.444),j,d[j,k]

def simulation_links(nodes,clouds,m,split):
    rng=np.random.default_rng(512609+m+100*split)
    centers=np.array([v[0] for v in nodes])
    L=np.linalg.norm(centers[:,None]-centers[None],axis=-1)
    n=len(nodes)
    pairs=set()
    for i in range(n):
        for j in np.argsort(L[i]+(np.arange(n)==i)*1e9)[:3]:
            pairs.add(tuple(sorted((i,int(j)))))
    links={}
    for i,j in sorted(pairs):
        P=np.concatenate([clouds[i],clouds[j]])
        good,a,x=projected(P,nodes[i])
        ok,c,y=projected(P,nodes[j])
        k=rng.permutation(np.flatnonzero(good&ok))[:48]
        if len(k)<8:continue
        X=b.unit(x[k]+rng.normal(0,.003,(len(k),3)))
        Y=b.unit(y[k]+rng.normal(0,.003,(len(k),3)))
        bad=rng.random(len(k))<rng.uniform(.05,.45)
        Y[bad]=Y[bad][::-1]
        links[i,j]=np.c_[a[k],c[k],X,Y]
    # False candidate edges, including coherent but false rotated patterns.
    for _ in range(n):
        i,j=sorted(map(int,rng.choice(n,2,replace=False)))
        if (i,j) in links:continue
        X=b.unit(np.c_[rng.uniform(-.31,.31,(18,2)),np.ones(18)])
        Y=X@b.exp(rng.normal(0,.09,3))
        if rng.random()<.5:Y=Y[::-1]
        links[i,j]=np.c_[np.full(18,rng.integers(len(nodes[i][2]))),
                           np.full(18,rng.integers(len(nodes[j][2]))),X,Y]
    return links

def make(m,split=False):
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
    states=[];scores=[];sizes=[];zero=[]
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
            states.append((Q,r));scores.append(v);sizes.append(stop-start)
            zero.append(opt.logits(z)/np.sqrt(stop-start))
            if m<8:
                nodes.append((center,A,C[start:stop],T[start:stop],bank['q'+str(m)][j]*.0001))
                clouds.append(P@A+center)
    links=archived(m,groups) if m>=15 else simulation_links(nodes,clouds,m,split)
    factors0=aggregate(m,env,states,links)
    y=p.labels(m,groups)
    if split:y=np.repeat(y,2)
    print('region',m,'split',split,'nodes',len(y),'edges',len(links),flush=True)
    return np.stack(scores),np.array(sizes),np.stack(zero),factors0,y
