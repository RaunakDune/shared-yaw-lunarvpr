"""Fit only on even simulation regions; seal this directory before evaluation."""
from transport import *
from continuous_fit import angles
import json,csv,hashlib
lock=Path('freeze.sha256')
grid=[(.08,.20,.8),(.08,.55,.5),(.15,.2,.5),(.15,.55,.8),(.15,.55,.5)]
weights=[0.,1.,3.,8.,16.]
modes=['identity','reject','row','balanced','uot']

def verify():
    for line in lock.read_text().splitlines():
        h,f=line.split()
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError(f)

def fit():
    assert not lock.exists()
    losses=[]
    for h in grid:
        score=[]
        for split in [False,True]:
            rows=[]
            for m in [0,2,4,6]:
                s=load(m,split)
                o=s.observations(s.best)
                sol,_=whole(s,o,h,'uot')
                delta=rescore(s,o,sol,h,'uot')
                rows.append([float(e.score(logits(marginal(s.Z),delta,w),s.y)[:,1].mean()) for w in weights])
            score.append(np.mean(rows,0))
        losses.append(np.mean(score,0).tolist())
        print(h,losses[-1],flush=True)
    i,k=min(((i,k) for i in range(len(grid)) for k in range(1,len(weights))),key=lambda z:losses[z[0]][z[1]])
    cfg=dict(params=grid[i],weight=weights[k],grid=grid,weights=weights,loss=losses)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def metrics(s,obs,sol,plan):
    P,T,W=sol[:3]
    test=~s.train
    err=angles(obs[test],*s.arrays(test),T,W)
    r=dict(test_deg=float(np.median(err)),turn=float(np.median(np.linalg.norm(W,axis=1))*180/np.pi),
           shift=float(np.median(np.linalg.norm(T,axis=1))))
    if plan is not None:
        i,j,mass,val=plan
        out=np.bincount(i,mass)
        incoming=np.bincount(j,mass)
        r.update(total=float(mass.sum()),offdiag=float(mass[i!=j].sum()),low=int(sum(out<.5)),
                 row_err=float(max(abs(out-1))),col_err=float(max(abs(incoming-1))))
    if hasattr(s,'truth'):
        r['position']=float(np.median(np.linalg.norm(s.X[s.cols]+T-s.truth,axis=1)))
    return r,err

def evaluate(tag):
    verify()
    cfg=json.load(open('config.json'))
    h=cfg['params'];w=cfg['weight']
    archive={};stats={};decisions=[];data=[]
    for m in ([15,16,17] if tag=='apollo' else [1,3,5,7]):
        s=load(m,tag=='split')
        obs=s.observations(s.best)
        z={'graph':marginal(s.Z)}
        stats[m]={}
        def save(key,value):archive[str(m)+'_'+key]=value
        save('raw',s.raw)
        for mode in ['previous']+modes:
            if mode=='previous':
                sol=network(s,obs,.018)
                plan=None
                delta=contrast(s,obs,.018,sol,'full')
                z[mode]=logits(z['graph'],delta,8.)
            else:
                sol,plan=whole(s,obs,h,mode)
                delta=rescore(s,obs,sol,h,mode)
                z[mode]=logits(z['graph'],delta,w)
            stats[m][mode],err=metrics(s,obs,sol,plan)
            save(mode+'_error',err)
            if plan is not None:
                i,j,mass,val=plan
                if mode=='uot':
                    save('support',np.stack([i,j]).astype(np.int32))
                    save('cost',val)
                    save('initial_P',sol[0])
                    save('initial_T',sol[1])
                    save('initial_W',sol[2])
                if mode in ('balanced','row','uot'):save(mode+'_mass',mass)
                else:save(mode+'_mass',mass[i==j])
            print(tag,m,mode,int(e.score(z[mode],s.y)[:,0].sum()),flush=True)
        chosen=z['uot'].argmax(1)
        o=s.observations(chosen)
        sol,plan=whole(s,o,h,'uot')
        stats[m]['final'],err=metrics(s,o,sol,plan)
        for k,v in zip(['P','T','W'],sol):save(k,v)
        save('final_error',err);save('final_mass',plan[2]);save('final_support',np.stack(plan[:2]).astype(np.int32))
        save('final_obs',o);save('cameras',s.cameras);save('centers',s.X[s.col(chosen)]+sol[1])
        for k,v in z.items():save(k,v)
        a={k:e.score(v,s.y) for k,v in z.items()}
        a['full']=a['uot']
        data.append((a,s.y))
        for j,y in enumerate(s.y):
            d=dict(region=m,group=j,station=y)
            for k,v in z.items():
                d[k]=v[j].argmax() if sum(v[j]==v[j].max())==1 else -1
                d[k+'_confidence']=a[k][j,3]
            decisions.append(d)
    np.savez_compressed(tag+'.npz',**archive)
    Path(tag+'.json').write_bytes((json.dumps(stats,indent=2,allow_nan=False)+'\n').encode())
    with open(tag+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(decisions[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(decisions)
    e.show(tag,{('sky' if k=='graph' else k):np.concatenate([a[k] for a,y in data]) for k in z})
    for k in list(z)[:-1]:e.paired(data,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:fit()
    else:
        for tag in sys.argv[1:] or ['simulation','split','apollo']:
            assert tag in ('simulation','split','apollo')
            evaluate(tag)
