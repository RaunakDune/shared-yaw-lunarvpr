"""Conditional station re-ranking with appearance-weighted landmark discovery."""
from imaging import *

lock=Path('freeze.sha256')
grid=[(sd,t) for sd in (.012,.035,.09) for t in (.6,1.4)]
weights=[0.,.5,2.,8.,32.,128.]
modes=['uniform','shuffle','static','joint']

def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def appearance(desc,temp):
    ratio,distance,votes=desc.T
    score=(.78-ratio)*10+(.38-distance)*4+np.log((1+votes)/4)
    return np.exp(np.clip(score*temp,-4,4))

def infer(d,h,mode):
    sd,temp=h
    g=d['node'];f=d['frame'];K=len(d['z']);F=int(d['F'])
    use=d['train'];pair=d['pair'][:,use]
    i,j=pair
    w=appearance(d['desc'][use],temp)
    if mode=='uniform':w[:]=1
    if mode=='shuffle':w=np.random.default_rng(224).permutation(w)
    x,alt=d['obs']
    n=len(x)
    T=np.zeros((K,3));W=np.zeros((F,3));P=np.empty((0,3))
    def posterior(v):
        # Compete against alternative detections in the same partner panorama.
        a=i+n*g[j];c=j+n*g[i]
        den=.4+np.bincount(np.r_[a,c],np.r_[v,v])
        return v/np.sqrt(den[a]*den[c])
    for step in range(1 if mode=='static' else 3):
        y=corrected(x,g,f,T,W)
        prob=posterior(w*evidence(y,i,j,sd))
        label=cluster(g,pair,prob,.55)
        if mode!='static':T,W,P=adjust(x,g,f,label,K,F)
    y=corrected(x,g,f,T,W)
    scores=[]
    endpoints=np.unique(pair)
    for query in [x,alt]:
        both=np.vstack([query,y])
        strength=np.zeros(n)
        for a,c in [(i,j),(j,i)]:
            v=w*evidence(both,a,c+n,sd)
            den=.4+np.bincount(a+n*g[c],v)
            np.maximum.at(strength,a,v/den[a+n*g[c]])
        scores.append(np.bincount(g,strength,minlength=K)/np.maximum(1,np.bincount(g[endpoints],minlength=K)))
    return dict(delta=scores[0]-scores[1],label=label,prob=prob,P=P,T=T,W=W)

def calibrate(strict=True):
    assert not lock.exists()
    results=[]
    for split in [0,1,2]:
        for m in (0,2,4,6):
            d=cache(m,split)
            if strict:d=screened(d)
            print(sum(d["train"]),flush=True)
            losses=[]
            for h in grid:
                r=infer(d,h,'joint')
                losses.append([e.score(logits(d['z'],r['delta'],w),d['y'])[:,1].mean() for w in weights])
            results.append(losses)
            print('fit',m,split,flush=True)
    mean=np.mean(results,0)
    i,k=np.unravel_index(np.argmin(mean[:,1:]),mean[:,1:].shape)
    cfg=dict(params=grid[i],weight=weights[k+1],grid=grid,weights=weights,mean=mean.tolist(),by_region=results)
    print(cfg['params'],cfg['weight'],mean)
    Path('config.json' if strict else 'initial_grid.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def consensus(d,mask):
    """Frame-pair rotation consensus from fitting matches alone."""
    i,j=d['pair']
    key=d['frame'][i]*int(d['F'])+d['frame'][j]
    ix=np.flatnonzero(mask)
    ix=ix[np.argsort(key[ix],kind='stable')]
    valid=np.zeros(len(mask),bool)
    def basis(x,a,c):
        u=x[a]
        t=np.cross(u,x[c])
        t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
        return np.stack([u,np.cross(t,u),t],axis=2)
    for k in np.split(ix,np.flatnonzero(np.diff(key[ix]))+1):
        if len(k)<4:continue
        x=d['rays'][i[k]];y=d['rays'][j[k]]
        a,c=np.triu_indices(len(k),1)
        dx=np.linalg.norm(x[a]-x[c],axis=1)
        dy=np.linalg.norm(y[a]-y[c],axis=1)
        ok=(dx>.045)&(abs(dx-dy)<.009)
        if not ok.any():continue
        a,c=a[ok],c[ok]
        R=basis(x,a,c)@basis(y,a,c).transpose(0,2,1)
        hit=np.linalg.norm(x@R-y,axis=2)<.009
        good=hit[hit.sum(1).argmax()]
        if sum(good)<4:continue
        U,_,V=np.linalg.svd(x[good].T@y[good])
        U[:,-1]*=np.linalg.det(U@V)
        good=np.linalg.norm(x@U@V-y,axis=1)<.009
        if sum(good)>=4 and np.linalg.norm(np.ptp(x[good],axis=0))>.08:
            valid[k[good]]=True
    return valid

def screened(d):
    return dict(d,train=consensus(d,d['train']))



def heldout(d,T,W):
    # Symmetric prediction of the partner ray using the source DEM median.
    x=corrected(d['obs'][0],d['node'],d['frame'],T,W)
    i,j=d['pair'][:,d['test']]
    def err(u,v):
        P=x[u,:3]+x[u,3:6]*x[u,8,None]
        pred=b.unit(P-x[v,:3])
        return np.rad2deg(np.arccos(np.sum(pred*x[v,3:6],axis=1).clip(-1,1)))
    return (err(i,j)+err(j,i))*.5

def evaluate(tag,split):
    verify()
    records=[];archive={};scores=[]
    for m in ([15,16,17] if tag=='apollo' else [1,3,5,7]):
        d=cache(m,split,True)
        y=d['y'];z={'pivot':d['z']}
        def save(k,v):archive[str(m)+'_'+k]=v
        for k in ['y','pair','ids','node','frame','test','train','desc','rays','cols']:save(k,d[k])
        save('pivot_error',heldout(d,np.zeros((len(y),3)),np.zeros((int(d['F']),3))))
        for prefix,x,conf in [('',d,'initial_grid'),('verified_',screened(d),'config')]:
            params=json.load(open(conf+'.json'))
            save(prefix+'fit',x['train'])
            for mode in modes:
                k=prefix+mode
                r=infer(x,params['params'],mode)
                z[k]=logits(d['z'],r['delta'],params['weight'])
                for field,value in r.items():save(k+'_'+field,value)
                save(k+'_error',heldout(d,r['T'],r['W']))
        for k,v in z.items():save(k,v)
        a={k:e.score(v,y) for k,v in z.items()}
        for j,truth in enumerate(y):
            row=dict(region=m,group=j,station=truth)
            for k,v in z.items():
                row[k]=v[j].argmax() if sum(v[j]==v[j].max())==1 else -1
                row[k+'_confidence']=a[k][j,3]
            records.append(row)
        print(tag,m,{k:int(v[:,0].sum()) for k,v in a.items()},flush=True)
        scores.append((a,y))
    np.savez_compressed(tag+'.npz',**archive)
    with open(tag+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    e.show(tag,{('sky' if k=='pivot' else k):np.concatenate([a[k] for a,y in scores]) for k in z})
    for key in ('joint','verified_joint'):
        print('paired',key)
        for a,y in scores:a['full']=a[key]
        for base in ('pivot',key.replace('joint','uniform'),key.replace('joint','static')):e.paired(scores,base)

if __name__=='__main__':
    for tag,split in [('simulation',0),('split',1),('interleaved',2),('apollo',0)]:
        if not sys.argv[1:] or tag in sys.argv[1:]:evaluate(tag,split)
