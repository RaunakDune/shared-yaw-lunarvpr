"""Run from geoval. Calibration uses the unchanged geographic graph trainer."""
import csv, hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('../geograph').resolve()))
from data import make, axes, normalize, marginal, beliefs, unary, M, p, opt, base, initial, aggregate
from evaluate_graph import prior, train
sys.path.insert(0,str(Path('../marginal').resolve()))
from bundle_mask import matches

def masked(m):
    d=np.load(f'../marginal/input{m}.npz')
    lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    groups=[]
    for i in np.unique(lab['pan']):
        ix=np.flatnonzero(lab['pan']==i)
        groups.append(ix[np.argsort(lab['frame'][ix])])
    archive=np.load(f'../marginal/input_bundle{m}.npz')
    bank=np.load(f'../adjustment/proposals{m}.npz')['bank']
    w=np.exp(-np.arange(-4,5)**2/2)
    T=sum(h*np.roll(bank,i,axis=-1) for i,h in zip(range(-4,5),w/w.sum()))
    data=groups,d['edge'],d['f'],{},archive['A']/np.array([500,2,500,500]),T.reshape(-1,3600)
    env,_,_=M.maps(m)
    states=[];scores=[]
    for j,ids in enumerate(groups):
        obs=archive[f'arr_{j}']
        tr=base.split(obs,j)[0] if len(obs) else obs
        if len(tr):
            _,r,v,Q,_=initial(data,ids,tr)
        else:
            raw,pose,_=opt.solve_group(data,ids,{'zero':[(0,1)]})
            v=raw['zero_0_1'].ravel()
            Q=opt.rotations(pose['zero_0_1'].reshape(len(ids),-1,3))
            r=0.
        states.append((Q,r));scores.append(v)
    E=aggregate(m,env,states,matches(groups,archive['match']))
    return np.stack(scores),np.array(list(map(len,groups))),None,E,p.labels(m,groups)

def distance(a,b):
    return 3474800*np.arcsin(np.minimum(1,np.linalg.norm(a[:,None]-b,axis=-1)/2))

def run(m,kind,cfg):
    record=masked(m) if kind=='masked' else make(m,kind=='split')
    U=prior(record,cfg['beta'])
    E,y=record[-2:]
    n=len(y)
    sites=axes(m)[:,1]
    D=distance(sites,sites)[y][:,y]
    pivot=normalize(marginal(U))
    cache={}
    def infer(ids):
        ids=tuple(sorted(ids))
        if ids not in cache:
            pos={k:j for j,k in enumerate(ids)}
            edges={(pos[i],pos[j]):a for (i,j),a in E.items() if i in pos and j in pos}
            z,k,err=beliefs(U[list(ids)],edges,cfg['weight'])
            prob=normalize(marginal(z))
            degree=np.bincount(np.array(list(edges),int).ravel(),minlength=len(ids))
            np.testing.assert_allclose(prob[degree==0],pivot[list(ids)][degree==0])
            np.testing.assert_allclose(prob.sum(1),1)
            cache[ids]={i:(prob[j],degree[j],err) for j,i in enumerate(ids)}
        return cache[ids]
    full=infer(range(n))
    rows=[]
    def add(case,i,ids,rep=0):
        a,deg,err=(pivot[i],0,0.) if case=='pivot' else infer(ids)[i]
        t=y[i]
        rows.append(dict(kind=kind,region=m,case=case,group=i,station=t,rep=rep,
                         keep='.'.join(map(str,sorted(ids))),degree=deg,residual=err,
                         choice=a.argmax(),confidence=a.max(),hit=int(a.argmax()==t),
                         loss=-np.log(a[t]),brier=1-2*a[t]+a@a))
    rng=np.random.default_rng(62749+m)
    for i in range(n):
        add('pivot',i,[i])
        add('full',i,range(n))
        for radius in [0,500,1000,2000,5000]:
            keep=[j for j in range(n) if i==j or D[i,j]>radius]
            assert all(y[i]!=y[j] for j in keep if i!=j)
            add('exclude'+str(radius),i,keep)
            if radius==1000 and m>=15:
                for rep in range(100):
                    others=rng.choice(np.delete(np.arange(n),i),len(keep)-1,replace=False)
                    add('random',i,[i,*others],rep)
    choices=[np.flatnonzero(y==t) for t in np.unique(y)]
    if m>=15:
        for rep,ids in enumerate(itertools.product(*choices)):
            for i in ids:add('unique',i,ids,rep)
        # Globally separated observations with no privileged query.
        for rep in range(500):
            ids=[]
            for i in rng.permutation(n):
                if all(D[i,j]>1000 for j in ids):ids.append(i)
            for i in ids:add('spaced',i,ids,rep)
    print(kind,m,len(cache),'graphs',len(rows),'predictions',flush=True)
    return rows

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

if __name__=='__main__':
    if sys.argv[1:]==['train']:
        train()
    else:
        verify()
        cfg=json.load(open('config.json'))
        train_sites=np.concatenate([axes(i)[:,1] for i in range(0,8,2)])
        for kind in ['complete','split','original','masked']:
            rows=[]
            for m in ([1,3,5,7] if kind in ['complete','split'] else [15,16,17]):
                print(m,'nearest calibration site (m)',distance(axes(m)[:,1],train_sites).min(),flush=True)
                rows.extend(run(m,kind,cfg))
            import gzip
            with gzip.open(kind+'.csv.gz','wt',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader();w.writerows(rows)
