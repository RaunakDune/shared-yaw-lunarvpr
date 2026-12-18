"""Run from multibase/. Labels are joined after constructing every score."""
from wide import *
import hashlib,csv,json
methods=['pivot','zero','two','within','coarse','blur','unweighted','reversed','full']
weights=[.5,2.,6.,16.]
lock=Path('freeze.sha256')

def verify():
    for line in lock.read_text().splitlines():
        h,f=line.split()
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError(f)

def trial(m):
    with chdir('../adjustment'):data=opt.load(m)
    groups=data[0]
    step=5 if (m==17 or (m<8 and m//2%2)) else 2
    if m<8:
        g,q=synthetic(m,step)
    else:
        g=np.load('nac_tiles.npz')[str(m)].astype(float)
        tracks=np.load(f'../pivot_ba/tracks{m}.npz')
        assert tracks['pixels']==np.load(f'../spectral/links{m}.npz')['pixels']
        proposals=proposed(m,groups)
    low=coarse(g,step)
    scores=[];rows=[];pairs=[]
    for j,ids in enumerate(groups):
        if m<8:
            obs,pts,C,truth=simulate(m,j,q[j:j+1],step)
            cand=[synthetic_pair(m,j,pts,C,truth)]
            train=np.random.default_rng(47231+j).permutation(len(pts))%5!=0
        else:obs=tracks[f'arr_{j}'];cand=proposals[j]
        tr,_=base.split(obs,j)
        R,r,v,Q,z=initial(data,ids,tr)
        X=cloud(tr,R,r)
        first=cloud(tr,R,r,True)
        row=dict(region=m,group=j,step=step,tracks=len(X),multi=sum(np.bincount(tr[:,1].astype(int))>2),
                 radius=r,median_span=np.median(X[:,7]),median_first=np.median(first[:,7]))
        extra=[]
        for k,(i,x,y,target) in enumerate(cand):
            if len(x)<14:continue
            Y,span,valid,static=widepair(x,y,R[i],314159+1000*j+k)
            pairs.append([m,j,i,target,len(x),len(Y),span,valid,static])
            if len(Y):
                Y[:,0]=i
                extra.append(Y)
        W=np.concatenate(extra) if extra else np.empty((0,8))
        row.update(wide_pairs=len(extra),wide_points=len(W))
        use=lambda X:(X[:,4]>1)&(X[:,4]<100)&(X[:,5]<.02)&(X[:,6]>.005)
        row['usable']=use(X).sum()
        row['wide_usable']=use(W).sum()
        if m<8:
            idx=np.flatnonzero(np.r_[True,np.diff(tr[:,1])>0])
            d=np.linalg.norm(pts[train]-C[tr[idx,0].astype(int)],axis=1)
            mask=use(X)&use(first)&(np.bincount(tr[:,1].astype(int))>2)
            row['matched']=sum(mask)
            for key,Z in [('all',X),('first',first)]:
                row[key+'_rel']=np.median(abs(Z[mask,4]/d[mask]-1)) if mask.any() else ''
        def combined(grid,step,X,aware=True,sign=1,wide=True,scale=None):
            a=evidence(X,Q,r,grid,step,aware,sign,scale)
            if wide and use(W).any():
                a=.75*a+.25*evidence(W,Q,r,grid,step,aware,sign,scale)
            assert np.isfinite(a).all()
            return a
        A={'two':combined(g,step,first,wide=False),'within':combined(g,step,X,wide=False),
           'full':combined(g,step,X),'coarse':combined(low,50,X),'blur':combined(low,50,X,scale=step),'unweighted':combined(g,step,X,False),
           'reversed':combined(g,step,X,True,-1)}
        def logits(a):return opt.logits(a.reshape(-1,5))/np.sqrt(len(ids))
        result={'pivot':logits(v),'zero':logits(z)}
        for key,a in A.items():
            for w in weights:result[key+str(w)]=logits(v+w*a)
        scores.append(result);rows.append(row)
    y=p.labels(m,groups)
    print('block',m,flush=True)
    return {k:np.stack([s[k] for s in scores]) for k in scores[0]},y,rows,pairs

def choose(z,w):
    return {k:z[k if k in ('pivot','zero') else k+str(w)] for k in methods}

def fit():
    assert not lock.exists()
    a=[trial(m) for m in (0,2,4,6)]
    z={k:np.concatenate([s[k] for s,*_ in a]) for k in a[0][0]}
    y=np.concatenate([u[1] for u in a])
    losses={}
    for w in weights:
        v=choose(z,w)['full']
        losses[w]=float(e.score(v*p.calibrate(v,y),y)[:,1].mean())
    w=min(losses,key=losses.get)
    beta={k:float(p.calibrate(v,y)) for k,v in choose(z,w).items()}
    cfg=dict(weight=w,loss=losses,beta=beta,pivot_loss=float(e.score(z['pivot']*beta['pivot'],y)[:,1].mean()))
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
    print(cfg)

def run(real):
    verify()
    cfg=json.loads(Path('config.json').read_text())
    rows=[];data=[];pairs=[];archive={}
    tag='apollo' if real else 'simulation'
    for m in ((15,16,17) if real else (1,3,5,7)):
        scores,y,records,links=trial(m)
        z=choose(scores,cfg['weight'])
        a={k:e.score(v*cfg['beta'][k],y) for k,v in z.items()}
        print({k:int(v[:,0].sum()) for k,v in a.items()},flush=True)
        for j,r in enumerate(records):
            r['station']=y[j]
            for k in methods:
                v=z[k][j]
                r[k]=v.argmax() if (v==v.max()).sum()==1 else -1
                r[k+'_confidence']=a[k][j,3]
        archive.update({f'{k}{m}':v for k,v in z.items()})
        rows.extend(records);pairs.extend(links);data.append((a,y))
    np.savez_compressed(tag+'.npz',**archive)
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    with open(tag+'_pairs.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['region','group','camera','partner_or_sim_metres','matches','accepted_inliers','span','moving','static'])
        w.writerows(pairs)
    e.show(tag,{('sky' if k=='zero' else k):np.concatenate([a[k] for a,y in data]) for k in methods})
    for k in methods[:-1]:e.paired(data,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:fit()
    else:
        if sys.argv[1:]!=['apollo']:run(False)
        if sys.argv[1:]!=['simulation']:run(True)
