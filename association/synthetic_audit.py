"""Post hoc pair recovery on observations available to the solver."""
from audit import assignment,verify,modes,M,b,np
from prepare import axes,bank,projected
verify()
# Replay the same seeded point generator as continuous/labels_check.py.
def identities(m,split,q,step):
    truth=np.load(f'../panorama/pset{m}.npz')['truth']
    frames=axes(m)
    nodes=[];clouds=[]
    for j in range(12):
        obs,P,C,T,_=M.synth(m,j,q[j:j+1],step)
        dx,dz=truth[j,0,5:7]
        A=frames[j]
        center=np.array([dx,1737400+bank['h'+str(m)][j,0],dz])@A
        for start,stop in ([(0,6),(6,12)] if split else [(0,12)]):
            nodes.append((center,A,C[start:stop],T[start:stop],bank['q'+str(m)][j]*.0001))
            clouds.append(P@A+center)
    rng=np.random.default_rng(3077+m+100*split)
    P=np.unique(np.concatenate(clouds),axis=0)
    lookup={}
    for i,node in enumerate(nodes):
        ok,idx,x=projected(P,node)
        rays=b.unit(x+rng.normal(0,.003,x.shape))
        for l in np.where(ok)[0]:lookup[i,idx[l],*rays[l]]=l
    return lookup


def pairs(x):
    n=np.unique(x,axis=0,return_counts=True)[1]
    return (n*(n-1)//2).sum()

for split in [False,True]:
    data=np.load(('split' if split else 'simulation')+'.npz')
    missing=reachable=0
    totals=np.zeros((len(modes),2,3),int)
    for m in (1,3,5,7):
        step=5 if m//2%2 else 2
        _,q=M.g.synthetic(m,step)
        lookup=identities(m,split,q,step)
        a=lambda key:data[str(m)+'_'+key]
        table=a('raw')
        table=table[table[:,1]==0]
        label=np.array([lookup.get(tuple(row[2:]),-1) for row in table])
        t=np.unique(table[:,0],return_inverse=True)[1].ravel()
        real=label>=0
        truth=pairs(label[real])
        assert truth>0
        # A missing true pair can only meet if its two rows share a target track.
        from itertools import combinations
        slots=[set() for _ in t]
        for i,j in a('support').T:slots[i].add(t[j])
        for point in np.unique(label[real]):
            for i,j in combinations(np.flatnonzero(label==point),2):
                if t[i]!=t[j]:
                    missing+=1
                    reachable+=int(bool(slots[i]&slots[j]))
        for k,mode in enumerate(modes):
            z,mass=assignment(a,mode,t)
            for g,threshold in enumerate([0,.5]):
                use=mass>=threshold
                good=real&use
                totals[k,g]+=[pairs(np.c_[z[good],label[good]]),pairs(z[use]),truth]
    print('reachable missing pairs',reachable,missing)
    assert missing==totals[0,0,2]-totals[0,0,0]
    print('split',split,'mode, threshold, TP, predicted, truth, precision, recall')
    for mode,counts in zip(modes,totals):
        for gate,(tp,p,y) in zip([0,.5],counts):
            print(mode,gate,tp,p,y,round(tp/p,5),round(tp/y,5))
