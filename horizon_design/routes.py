"""Three compass looks. Exact terminal accuracy with a path cap and optional expected budget."""
from frames import *

def route_tables(Q):
    n=len(Q)
    # history index 4*initial heading + initial outcome
    prior=Q[:,:12].reshape(n,48).T/(12*n)
    pair=prior[:,None,None,:]*Q.transpose(1,2,0)[None]
    mass=pair.sum(-1)
    greedy=pair.max(-1).sum(-1)
    first=np.arange(48)//4
    greedy[np.arange(48),first]=-np.inf
    val=np.full((2,48,60,4),-np.inf)
    act=np.zeros(val.shape,int)
    for a in range(60):
        for moving in range(2 if a<12 else 1):
            candidates=np.arange(12,60) if moving else np.arange(a//12*12,a//12*12+12)
            candidates=candidates[candidates!=a]
            scores=(pair[:,a,:,:,None,None]*Q[:,candidates]).max(2).sum(-1)
            scores=np.where(candidates==first[:,None,None],-np.inf,scores)
            val[moving,:,a]=scores.max(-1)
            act[moving,:,a]=candidates[scores.argmax(-1)]
    def solve(price,short=False):
        # price in units of probability of correct recognition per move
        walk=val[1]-price*mass>val[0]
        g=np.maximum(val[0],val[1]-price*mass).sum(-1)
        g[:,12:]-=price*mass[:,12:].sum(-1)
        g[np.arange(48),first]=-np.inf
        a=(greedy if short else g).argmax(-1)
        b=np.where(walk,act[1],act[0])[np.arange(48),a]
        move=(a[:,None]>=12)|(b>=12)
        assert np.all(a!=first) and np.all(b!=first[:,None]) and np.all(b!=a[:,None])
        assert np.all((a[:,None]<12)|(a[:,None]//12==b//12))
        return a,b,float((mass[np.arange(48),a]*move).sum())
    return solve

def policies(Q):
    solve=route_tables(Q)
    base=solve(0)
    stay=solve(2.)
    assert stay[2]==0
    configs={'stay':[(1.,stay)],'greedy':[(1.,solve(0,True))],'adaptive':[(1.,base)]}
    low,high=0.,2.
    if base[2]<=.2:configs['limited']=[(1.,base)]
    else:
        left,right=base,stay
        for _ in range(44):
            mid=(low+high)/2
            opt=solve(mid)
            if opt[2]>.2:left,low=opt,mid
            else:right,high=opt,mid
        mix=(.2-right[2])/(left[2]-right[2])
        configs['limited']=[(mix,left),(1-mix,right)]
    return configs

def evaluate(Q,T,route):
    a,b,_=route
    def joint(M):
        u=M[:,:12].reshape(len(M),48)
        return (u[:,:,None,None]*M[:,a,:,None]*M[:,b])/(12*len(M))
    mass=joint(T)
    assert abs(mass.sum()-1)<1e-9
    score=joint(Q)
    hit=np.take_along_axis(mass,score.argmax(0,keepdims=True),axis=0).sum()
    loss=-(mass*np.log2((score/score.sum(0,keepdims=True)).clip(1e-300))).sum()
    second=mass[:,a>=12].sum()
    third=mass.sum((0,3))[(a[:,None]<12)&(b>=12)].sum()
    return np.array([hit,loss,15*(second+third),second,third])

def routes(m):
    M=maps(m).reshape(5,-1,60,4,4).sum(-2)
    Q=M[0]
    cfg=policies(Q)
    rows=[]
    for case,T in zip(['native','40m','long','noise','compound'],M):
        scores={k:sum(w*evaluate(Q,T,r) for w,r in c) for k,c in cfg.items()}
        if case=='native':
            assert scores['limited'][2]<=3+1e-8
            assert scores['adaptive'][0]+1e-9>=max(v[0] for v in scores.values())
            assert scores['limited'][0]+1e-9>=scores['stay'][0]
        for k,(hit,loss,travel,early,late) in scores.items():
            rows.append(dict(region=m,case=case,policy=k,hit=hit,loss=loss,command_m=travel,
                actual_m=travel*(4 if case in ['long','compound'] else 1),early=early,late=late))
    return rows
