from model import *

def noise(c,n,angles):
    # Resample complete out-of-block residual trajectories on relative sweep indices.
    # All hypotheses share the same bank with their true coordinate relabeled.
    r=np.asarray(c['residual'])
    rng=np.random.default_rng(15907)
    r=r[:,np.argsort(shortlist(12))]
    v=np.stack([a[:,np.r_[0,rng.permutation(11)[:n-1]+1]] for a in r])
    v-=v.mean(2,keepdims=True)
    index=(angles[None]+rng.integers(8,size=(len(v),1)))%8
    e=v[np.arange(len(v))[:,None],index]
    e-=e.mean(0,keepdims=True)
    return np.stack([np.roll(e,s,axis=2) for s in range(n)])

def forecast_scores(A,B,G,ids,pool,c):
    p,z,X=features(A,B,G,ids,pool)
    b=np.array(c['b'])
    mu=X[...,:len(b)]@b
    e=noise(c,len(p),np.floor(8*np.array(pool)/len(A)).astype(int))
    return p,z,mu,e+mu[:,None]

def risks(p,z,samples,sets,k):
    # Compute terminal loss under each possible station, then integrate.
    n=len(p)
    ind=np.arange(n)
    vals=[]
    for subset in sets:
        x=(z+samples[:,:,subset,:].sum(2))/np.sqrt(k+len(subset))
        x-=x[ind,:,ind][:,:,None]
        top=x.max(-1)
        loss=(top+np.log(np.exp(x-top[:,:,None]).sum(-1)))/np.log(2)
        vals.append((p@loss.mean(1),p@((top==0)&((x==0).sum(-1)==1)).mean(1)))
    return np.array(vals)

def plan(A,B,G,budget,c,mode):
    ids=[0,1]
    pool=shortlist(len(A))
    while len(ids)<budget:
        p,z,mu,samples=forecast_scores(A,B,G,ids,pool,c)
        r=1 if mode=='myopic' else budget-len(ids)
        sets=list(itertools.combinations(range(len(pool)),r))
        risk=risks(p,z,samples,sets,len(ids))
        def rank(v):
            return np.lexsort((v[:,0],-v[:,1]))[0] if mode=='accuracy' else v[:,0].argmin()
        best=sets[rank(risk)]
        if mode=='fixed':
            ids.extend(pool[i] for i in best)
            break
        first=rank(risks(p,z,samples,[(i,) for i in best],len(ids))) if r>1 else 0
        ids.append(pool.pop(best[first]))
    return state(A,B,ids,headings(len(A)),old['temp'])[0],ids

def diagnostic(A,B,G,s,c):
    pool=list(range(2,len(A)))
    p,z,mu,x=forecast_scores(A,B,G,[0,1],pool,c)
    forecast=risks(p,z,x,[(i,) for i in range(len(pool))],2)[:,0]
    actual=evidence(A[pool],B[pool])
    loss=-np.log2(soft((z+actual)/np.sqrt(3))[:,s])
    return forecast,loss,((mu[s]-actual)**2).mean(1)

def evaluate(m,cfg):
    groups,y,H,P,B=load(m)
    G=geometry(H)
    rows=[];diag=[]
    for j,(idx,s) in enumerate(zip(groups,y)):
        A,D=P[idx],B[idx]
        for k in [4,6,8]:
            for mode in ['replan','accuracy','fixed','myopic','history']:
                c=cfg['history' if mode=='history' else 'full']
                p,ids=plan(A,D,G,k,c,mode)
                hit,loss,conf,brier=measure(p,s)
                rows.append(dict(region=m,group=j,station=s,budget=k,mode=mode,hit=hit,
                    bits=loss,confidence=conf,brier=brier,ids=' '.join(map(str,ids))))
        # Truth is supplied for diagnostic scoring after decisions only.
        for key,c in cfg.items():
            fr,loss,mse=diagnostic(A,D,G,s,c)
            for i,(f,l,e) in enumerate(zip(fr,loss,mse)):
                diag.append(dict(region=m,group=j,station=s,model=key,index=i+2,
                    predicted=f,actual=l,conditional_mse=e))
    return rows,diag

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

if __name__=='__main__':
    verify()
    cfg=json.loads(Path('config.json').read_text())
    rows=[];diag=[]
    for m in test+apollo:
        a,b=evaluate(m,cfg)
        rows.extend(a);diag.extend(b)
        print(m,flush=True)
    save('images',rows)
    save('predictions',diag)
