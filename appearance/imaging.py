"""Join fresh feature endpoints to the independent pivot camera hypotheses."""
import sys,hashlib,json,csv
from pathlib import Path
from contextlib import chdir
import numpy as np
sys.path.insert(0,str(Path('../discovery').resolve()))
from discover import M,opt,b,e,logits,marginal,cluster,adjust,evidence,corrected
from prepare import poses,initial,base,subset,unary,project,cfg,p

def build(m,split):
    with chdir('../adjustment'):data=opt.load(m)
    groups=data[0]
    with np.load(f'features{m}.npz') as d:
        assert d['pixels']==np.load(f'../spectral/links{m}.npz')['pixels']
        a=d['matches'];h=d['h']
        F=int(d['frames'])
    env,q,step=M.maps(m)
    A,X=poses(m)
    states=[];U=[];node=np.full(F,-1);cam=np.full(F,-1)
    if m>=15:archive=np.load(f'../pivot_ba/tracks{m}.npz')
    for j,ids in enumerate(groups):
        obs=M.synth(m,j,q[j:j+1],step)[0] if m<8 else archive[f'arr_{j}']
        if split==2:
            perm=np.array([0,1,4,5,8,9,2,3,6,7,10,11])
            ids=ids[perm]
            obs=obs.copy()
            obs[:,0]=np.argsort(perm)[obs[:,0].astype(int)]
        for lo,hi in ([(0,6),(6,12)] if split else [(0,len(ids))]):
            tr=base.split(obs,j)[0]
            if split:tr=subset(tr,lo,hi)
            if len(tr):
                R,r,v,Q,_=initial(data,ids[lo:hi],tr)
            else:
                raw,pose,_=opt.solve_group(data,ids[lo:hi],{'zero':[(0,1)]})
                v=raw['zero_0_1'].ravel()
                Q=opt.rotations(pose['zero_0_1'].reshape(hi-lo,-1,3))
                r=0.
            node[ids[lo:hi]]=len(states)
            cam[ids[lo:hi]]=np.arange(hi-lo)
            states.append((Q,r));U.append(unary(v,hi-lo,cfg['beta']))
    assert np.all(node>=0)
    U=np.array(U);z=marginal(U);K=len(z)
    y=np.repeat(p.labels(m,groups),2 if split else 1)
    order=np.argsort(-z,axis=1)[:,:2]
    cols=order*5+np.take_along_axis(U.reshape(K,-1,5).argmax(2),order,1)
    # Re-rank separately for each grouping without access to station labels.
    sim=h@h.T
    sim[node[:,None]==node]=-np.inf
    mask=np.zeros_like(sim,bool)
    mask[np.arange(F)[:,None],np.argsort(-sim,axis=1)[:,:10]]=True
    a=a[(mask|mask.T)[a[:,0].astype(int),a[:,1].astype(int)]]
    # Tentative links need a distinctive descriptor or a coherent neighborhood.
    a=a[(a[:,10]<.72)|((a[:,10]<.86)&(a[:,12]>=2))]
    endpoints=np.vstack([a[:,[0,2]],a[:,[1,3]]]).astype(int)
    keys,idx,inv=np.unique(endpoints,axis=0,return_index=True,return_inverse=True)
    rays=np.vstack([a[:,4:7],a[:,7:10]])[idx]
    ij=inv.reshape(2,-1)
    frame=keys[:,0];g=node[frame]
    # Withhold frame pairs by hash. Discard fitting links touching either endpoint.
    groupkeys=np.unique(a[:,:2].astype(int),axis=0,return_inverse=True)[1].ravel()
    test=np.random.default_rng(971+m).random(groupkeys.max()+1)[groupkeys]<.2
    train=~np.isin(ij,ij[:,test]).any(0)
    obs=np.zeros((2,len(keys),12))
    for j,(Q,r) in enumerate(states):
        ids=np.flatnonzero(g==j)
        if not len(ids):continue
        k=cols[j]
        for start in range(0,len(ids),2048):
            ix=ids[start:start+2048]
            C,D,ranges,mass=project(m,env[k],A[k],X[k],Q[:,k],r,cam[frame[ix]],rays[ix])
            obs[:,ix]=np.concatenate([C,D,ranges,mass[:,:,None]],2)
    print('input',m,split,len(a),sum(train),sum(test),len(keys),flush=True)
    return dict(z=z,y=y,obs=obs,node=g,frame=frame,ids=keys,pair=ij,train=train,test=test,
                desc=a[:,10:],rays=rays,F=F,cols=cols)

def cache(m,split,force=False):
    folder=Path('work');folder.mkdir(exist_ok=True)
    file=folder/f'{m}_{int(split)}.npz'
    if force or not file.exists():np.savez(file,**build(m,split))
    with np.load(file) as d:return dict(d)
