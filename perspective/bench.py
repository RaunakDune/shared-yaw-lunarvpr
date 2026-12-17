"""Compute comparisons on the same masks and confidence weights."""
import sys,numpy as np
sys.path.insert(0,'../transfer')
from projection import solve
from solver_api import run
from simulate import blocks,F,rotation
from attitude import match,predict
for name,_,_ in blocks:
    data=np.load(name+'.npz')
    E,T=data['edge'],data['terrain']
    vis=E[:,:,1].mean(1)>=.1
    zero=solve(T,E)[0]
    prev=run(T[:,:,None],E,F)[...,0].max(-1)
    scores,R=map(np.stack,zip(*(match(T,e,F) for e in E)))
    pred=predict(scores)
    true=np.repeat(np.arange(12),3)
    restored=R[np.arange(len(E)),pred]@np.array([rotation(0,0,k*90) for k in data['turn']])
    target=np.array([rotation(*p) for p in data['pose']])
    dist=np.rad2deg(np.arccos(np.clip(((restored*target).sum((1,2))-1)/2,-1,1)))
    np.savez_compressed(name+'_scores.npz',zero=zero,prev=prev,scores=scores,R=R,error=dist)
    print(name,vis.sum(),*[((predict(s)==true)&vis).sum() for s in (zero,prev,scores)],'within 5',((pred==true)&(dist<5)).sum(),flush=True)
