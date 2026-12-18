"""Replay the continuous study with masked observations and unchanged fitted settings."""
import sys,json
import numpy as np
from pathlib import Path
from contextlib import chdir
sys.path.insert(0,str(Path('../continuous').resolve()))
import geo_fit as g
from prepare import cfg,opt,M,p,initial,base,unary,tracks,poses,project,aggregate,beliefs,marginal
from geo_fit import e

def matches(groups,rows):
    index={frame:(j,k) for j,ids in enumerate(groups) for k,frame in enumerate(ids)}
    links={}
    for r in rows:
        i,a=index[int(r[0])];j,c=index[int(r[1])]
        assert i!=j
        t=np.r_[a,c,r[2:]]
        if j<i:i,j,t=j,i,np.r_[c,a,r[5:],r[2:5]]
        links.setdefault((i,j),[]).append(t)
    return {k:np.stack(v) for k,v in links.items()}

def bundle(m,d,groups,y):
    archive=np.load(f'input_bundle{m}.npz')
    bank=np.load(f'../adjustment/proposals{m}.npz')['bank']
    w=np.exp(-np.arange(-4,5)**2/2)
    T=sum(h*np.roll(bank,i,axis=-1) for i,h in zip(range(-4,5),w/w.sum()))
    data=groups,d['edge'],d['f'],{},archive['A']/np.array([500,2,500,500]),T.reshape(-1,3600)
    env,_,_=M.maps(m)
    states=[];U=[];fallback=[]
    for j,ids in enumerate(groups):
        obs=archive[f'arr_{j}']
        tr=base.split(obs,j)[0] if len(obs) else obs
        if len(tr):
            _,r,v,Q,_=initial(data,ids,tr)
        else:
            fallback.append(j)
            raw,pose,_=opt.solve_group(data,ids,{'zero':[(0,1)]})
            v=raw['zero_0_1'].ravel()
            Q=opt.rotations(pose['zero_0_1'].reshape(len(ids),-1,3))
            r=0.
        states.append((Q,r));U.append(unary(v,len(ids),cfg['beta']))
    U=np.stack(U)
    table,train,rejected=tracks(matches(groups,archive['match']),91670+m)
    E=aggregate(m,env,states,train)
    Z=beliefs(U,E,cfg['weight'])[0]
    A,X=poses(m)
    folder=Path('work');folder.mkdir(exist_ok=True)
    fn=folder/f'bundle{m}.npz'
    data0=dict(U=U,Z=Z,S=Z,table=table,conflicts=rejected,edges=len(E),centers=X,y=y)
    for i,(Q,r) in enumerate(states):
        t=table[table[:,2]==i]
        if not len(t):continue
        c,direction,ranges,mass=project(m,env,A,X,Q,r,t[:,3].astype(int),t[:,4:])
        data0['p'+str(i)]=np.concatenate([c,direction,ranges,mass[:,:,None]],2)
    np.savez(fn,**data0)
    old=g.cache_file
    try:
        g.cache_file=lambda *_:fn
        s=g.Scene(m,False)
    finally:g.cache_file=old
    assert not np.intersect1d(s.t[s.train],s.t[~s.train]).size
    params=json.load(open('../continuous/config.json'))
    width=params['width']
    obs=s.observations(s.best)
    sol=g.network(s,obs,width)
    delta=g.contrast(s,obs,width,sol,'full')
    z=g.logits(marginal(Z),delta,params['weight'])
    print('bundle links, train tracks, held out, fallback',len(E),len(np.unique(s.t[s.train])),len(np.unique(s.t[~s.train])),fallback)
    return dict(pivot=marginal(U),graph=marginal(Z),bundle=z),dict(table=table,delta=delta,T=sol[1],W=sol[2],rejected=sol[4])
