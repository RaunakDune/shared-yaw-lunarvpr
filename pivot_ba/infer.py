"""Disjoint-track geometric prediction and terrain retrieval."""
import sys,json,hashlib,csv
from pathlib import Path
from contextlib import chdir
import numpy as np
import sim,bundle as b
import solve as opt
from bias import s
from reconstruct import profile
from spectrum import Bank
p=s.p
e=s.e
lock=Path('freeze.sha256')

def verify():
    for row in lock.read_text().splitlines():
        h,name=row.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError(name)

def split(obs,j):
    ids=obs[:,1].astype(int)
    test=np.random.default_rng(47231+j).permutation(ids.max()+1)%5==0
    def take(k):
        a=obs[k].copy()
        a[:,1]=np.unique(a[:,1],return_inverse=True)[1]
        return a
    return take(~test[ids]),take(test[ids])

def predict(obs,R,radius):
    # Predict later track observations from its first ray. Never fit test points.
    c,t=obs[:,:2].astype(int).T
    anchor=np.flatnonzero(np.r_[True,np.diff(t)>0])[t]
    rays=b.world(R,c,obs[:,2:])
    f=b.forward(R)[c]
    inv=np.maximum(0,-rays[anchor,1]/1.6)
    pred=b.unit(rays[anchor]+radius*inv[:,None]*(f[anchor]-f))
    err=np.rad2deg(np.arccos((rays*pred).sum(1).clip(-1,1)))
    return err[anchor!=np.arange(len(obs))]

def controls(m,j):
    h=sim.radius_for(m,j)
    obs,truth=sim.tracks(m,j,h)
    tr,te=split(obs,j)
    return tr,te,truth,h

def tune():
    losses={}
    for sd in [.02,.05,.12]:
        loss=[]
        for m in (0,2,4,6):
            for j in range(12):
                tr,te,_,_=controls(m,j)
                R,h=b.fit(12,tr,True,depth_sd=sd)
                loss.append(np.median(predict(te,R,h)))
        losses[sd]=float(np.mean(loss))
    print('training angular errors',losses,flush=True)
    return min(losses,key=losses.get)

def components(n,obs):
    c,t=obs[:,:2].astype(int).T
    C=np.zeros((n,n),int)
    for i,j in b.pair_indices(t):np.add.at(C,(c[i],c[j]),1)
    C=C+C.T
    parts=[]
    left=set(range(n))
    while left:
        part={min(left)}
        while True:
            new=part.union(*[set(np.flatnonzero(C[i]>=4)) for i in part])
            if new==part:break
            part=new
        parts.append(sorted(part))
        left-=part
    return C,sorted(parts,key=len,reverse=True)

def calculate(m,sd):
    if m>=15:verify()
    with chdir('../adjustment'):data=opt.load(m)
    groups,E,f,sets,A,T=data
    if m>=15:
        arch=np.load(f'tracks{m}.npz')
        assert arch['pixels']==np.load(f'../spectral/links{m}.npz')['pixels']
    y=p.labels(m,groups)
    bank=Bank(T[::5])
    hp=json.loads(Path('../adjustment/config.json').read_text())['hyper']
    scores=[];metrics=[]
    for j,ids in enumerate(groups):
        n=len(ids)
        if m<8:
            tr,te,truth,h=controls(m,j)
        else:
            tr,te=split(arch[f'arr_{j}'],j)
        C,parts=components(n,tr)
        row=dict(region=m,group=j,tracks=int(tr[-1,1]+1),test_tracks=int(te[-1,1]+1),connected=len(parts[0]))
        if m<8:row['truth_m']=h
        for key,moving in [('pure',False),('full',True)]:
            R,r=b.fit(n,tr,moving,depth_sd=sd)
            row[key+'_deg']=np.median(predict(te,R,r))
            if moving:row['radius_m']=r
            pairs=[]
            for i in range(n-1):
                if C[i,i+1]>=4:
                    pairs.append(np.r_[ids[i],ids[i+1],C[i,i+1],0,(R[i]@R[i+1].T).ravel()])
            sets[key]=np.array(pairs).reshape(-1,13)
            row['adjacent']=len(pairs)
            if m<8:
                errors=[]
                for i in range(n-1):
                    if C[i,i+1]>=4:
                        Q=R[i]@R[i+1].T@truth[i+1]@truth[i].T
                        errors.append(np.rad2deg(np.arccos(np.clip((np.trace(Q)-1)/2,-1,1))))
                row[key+'_rot']=np.median(errors)
            # Known-site residual is for diagnostics only, apart from the station score.
            part=parts[0]
            prof=profile({ids[i]:R[i] for i in part},E,f)
            if prof is not None:
                z,w=prof
                shift=bank.score(z,w)[1][y[j]]
                residual=(z-np.roll(bank.z[y[j]],-shift))[w]
                row[key+'_bias']=np.median(residual)
                row[key+'_mae']=np.median(abs(residual))
            else:
                row[key+'_bias']=row[key+'_mae']=np.nan
        row['low_height_m']=b.fit(n,tr,True,1.4,sd)[1]
        row['high_height_m']=b.fit(n,tr,True,1.8,sd)[1]
        settings={'pure':[hp],'full':[hp],'zero':[(0,1)]}
        raw,_,_=opt.solve_group(data,ids,settings)
        scores.append({name.split('_')[0]:opt.logits(v)/np.sqrt(n) for name,v in raw.items()})
        metrics.append(row)
    print('finished',m,flush=True)
    return {k:np.stack([v[k] for v in scores]) for k in scores[0]},y,metrics

def train():
    if lock.exists():raise ValueError('frozen')
    sd=tune()
    data=[calculate(m,sd) for m in [0,2,4,6]]
    y=np.concatenate([v for _,v,_ in data])
    beta={k:p.calibrate(np.concatenate([r[k] for r,_,_ in data]),y) for k in data[0][0]}
    Path('fit.json').write_bytes((json.dumps(dict(sd=sd,beta=beta),indent=2)+'\n').encode())

def report(real):
    cfg=json.loads(Path('fit.json').read_text())
    tags=[15,16,17] if real else [1,3,5,7]
    rows=[];data=[]
    for m in tags:
        z,y,trace=calculate(m,cfg['sd'])
        z={k:v*cfg['beta'][k] for k,v in z.items()}
        a={k:e.score(v,y) for k,v in z.items()}
        print(m,'hits',[(k,int(v[:,0].sum())) for k,v in a.items()],flush=True)
        for i,r in enumerate(trace):
            r['station']=y[i]
            for k,v in z.items():r[k]=v[i].argmax() if sum(v[i]==v[i].max())==1 else -1
        rows.extend(trace)
        data.append((a,y))
    with open('apollo.csv' if real else 'simulation.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    pooled={k:np.concatenate([v[k] for v,y in data]) for k in a}
    for k,v in pooled.items():e.show(k,{'sky':v})
    for k in ['pure','zero']:e.paired(data,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:verify()
    if sys.argv[1:]!=['apollo']:report(False)
    if not sys.argv[1:] or sys.argv[1:]==['apollo']:report(True)
