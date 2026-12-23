"""Exact finite horizon on eight shortlisted frame indices, four signature outcomes."""
import sys,itertools
sys.path.insert(0,'../robust_active')
from robust import *
from functools import lru_cache

def shortlist(n):
    ids=[0,1]
    for _ in range(8):ids.append(spread(n,ids))
    return ids[2:]

def sensor(H,scale):
    # Retain signs of the quadratic and cubic polynomial projections.
    return channel(H[:,0],scale).reshape(len(H),72,4,4).sum(-2)

def values(p,w,X,r):
    # X[station,phase,action,observation]. Entries of each leaf tensor
    # are joint masses of the MAP station and the ordered observation tuple.
    def factors(ids):
        a=X[:,:,ids[0]]
        for j in ids[1:]:
            a=(a[...,None]*X[:,:,j,None,:]).reshape(*a.shape[:2],-1)
        return a
    @lru_cache(None)
    def F(ids):return factors(ids)
    leaf={}
    for ids in itertools.combinations(range(X.shape[2]),r):
        left=F(ids[:(r+1)//2])*w[:,:,None]
        if r==1:a=left.sum(1)
        else:a=left.transpose(0,2,1)@F(ids[(r+1)//2:])
        a=a.reshape(len(p),-1)*p[:,None]
        leaf[ids]=a.max(0).reshape((4,)*r)
    def options(ids,nextlevel):
        for k in range(X.shape[2]):
            if k not in ids:
                order=tuple(sorted(ids+(k,)))
                yield k,nextlevel[order].sum(axis=order.index(k))
    level=leaf
    for l in range(r-1,0,-1):
        level={ids:np.maximum.reduce([v for _,v in options(ids,level)])
               for ids in itertools.combinations(range(X.shape[2]),l)}
    root=np.array([v for _,v in options((),level)])
    batch={k:v.sum() for k,v in leaf.items()}
    assert root.max()+1e-10>=max(batch.values())>=p.max()-1e-10
    return root,batch

def replay(A,B,Q,budget,mode):
    ids=[0,1]
    h=headings(len(A))
    pool=shortlist(len(A))
    initial=None
    while len(ids)<budget:
        p,w=state(A,B,ids,h,old['temp'])
        r=budget-len(ids)
        X=Q[:,h[:,pool]]
        root,batch=values(p,w,X,1 if mode=='greedy' else r)
        if initial is None:initial=(float(root.max()),float(max(batch.values())))
        if mode=='batch':
            ids.extend(pool[i] for i in max(batch,key=batch.get))
        else:
            # Numerically tied choices prefer the earlier farthest-point index.
            ids.append(pool.pop(int(np.flatnonzero(root>=root.max()-1e-12)[0])))
    return state(A,B,ids,h,old['temp'])[0],ids,initial

def calibrate():
    scales=[.0625,.125,.25,.5,1.,2.,4.,8.,16.]
    losses=[]
    for m in train:
        groups,y,H,P,B=load(m)
        row=[]
        for s in scales:
            Q=sensor(H,s)
            row.append(np.mean([-np.log2(replay(P[ids],B[ids],Q,6,'adaptive')[0][j])
                                for j,ids in zip(y,groups)]))
        losses.append(row)
    return dict(scales=scales,loss=losses,scale=scales[np.mean(losses,0).argmin()])

if __name__=='__main__':
    cfg=calibrate()
    print(cfg['scale'],np.mean(cfg['loss'],0))
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
