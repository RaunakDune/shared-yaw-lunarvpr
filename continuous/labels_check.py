"""Post-evaluation diagnostic. Reconstruct synthetic point identities from the simulator seed."""
from study_fit import *
verify()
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

for split in [False,True]:
    a=np.load(('split' if split else 'simulation')+'.npz')
    totals=np.zeros((2,2),int)
    test=[];good=[]
    for m in (1,3,5,7):
        step=5 if m//2%2 else 2
        _,q=M.g.synthetic(m,step)
        lookup=identities(m,split,q,step)
        get=lambda s:a[str(m)+'_'+s]
        table=get('tracks')
        t=table[:,0].astype(int)
        labels=np.array([lookup.get(tuple(row[2:]),-1) for row in table])
        assert (labels>=0).any()
        # Any inconsistent union counts as a corrupted track, even if part is valid.
        valid=np.array([min(labels[t==i])>=0 and len(set(labels[t==i]))==1 for i in np.unique(t)])
        mask=valid[t[table[:,1]==0]]
        np.add.at(totals,(mask.astype(int),get('rejected').astype(int)),1)
        test.append(np.stack([get('test_'+k) for k in ['fixed','least','full','final']],1))
        good.append(valid[get('test_ids')])
    valid=np.concatenate(good);err=np.concatenate(test)
    print('split',split,'corrupt/clean training observations by retained/rejected',totals.tolist())
    print('test tracks clean / total',sum(valid),len(valid))
    for sel in (valid,~valid):
        print('median errors fixed, least, full, final',np.median(err[sel],0))
