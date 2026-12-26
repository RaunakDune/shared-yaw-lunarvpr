"""Relative camera rotations independent of the station scorer."""
import numpy as np
from functools import lru_cache
def rotation(pose):
    y,p,r=np.deg2rad(pose)
    c,s=np.cos,np.sin
    return np.array([[c(y),0,s(y)],[0,1,0],[-s(y),0,c(y)]])@np.array([[1,0,0],[0,c(p),s(p)],[0,-s(p),c(p)]])@np.array([[c(r),-s(r),0],[s(r),c(r),0],[0,0,1]])
@lru_cache(None)
def synthetic(name,index):
    m=int(name[1:])
    assert m<15
    seed={'t':812730,'p':190403,'f':657208}[name[0]]
    rng=np.random.default_rng(seed+100*m+index)
    rng.normal(0,30,2);rng.uniform(size=2)
    rng.normal(size=(811,811))
    if m<8:rng.uniform(size=2)
    yaw=rng.uniform(0,360);speed=rng.choice([-1,1] if m<8 else [1,-1])*rng.uniform(17,30)
    matrices=[]
    for i in range(12):
        matrices.append(rotation([yaw+i*speed+rng.normal(0,2),rng.uniform(-22,6),rng.uniform(-18,18)]))
        for n in [12,55,260]:rng.normal(size=(n,n))
        rng.uniform();rng.normal(size=(512,512));rng.uniform(size=3)
        rng.integers(40,205);rng.random()
    return np.stack(matrices)
def inertial(name,index,level):
    perfect=synthetic(name,index)
    rng=np.random.default_rng(7713+int(name[1:])*100+index)
    return perfect@np.stack([rotation(p*level) for p in rng.standard_normal((12,3))])
def angle(R):return np.rad2deg(np.arccos(np.clip((np.trace(R,axis1=-2,axis2=-1)-1)/2,-1,1)))
def graph(links,ids,all_frames):
    # R_ij = C_i.T @ C_j, where C maps camera rays to world coordinates.
    last=ids[-1]
    allowed=set(range(last+1)) if all_frames else set(ids)
    edges={k:[] for k in allowed}
    for row in links:
        a,b=map(int,row[:2])
        if a not in allowed or b not in allowed:continue
        if row[2]<5 or row[3]>.004:continue
        R=row[4:].reshape(3,3)
        cost=1+10/row[2]+100*row[3]
        edges[a].append((b,cost,R))
        edges[b].append((a,cost,R.T))
    D={last:0};rel={last:np.eye(3)};todo=set(allowed)
    while todo:
        k=min(todo,key=lambda j:(D.get(j,np.inf),j))
        if k not in D:break
        todo.remove(k)
        for j,c,R in edges[k]:
            if D.get(j,np.inf)>D[k]+c:
                D[j]=D[k]+c
                rel[j]=R.T@rel[k]
    return rel
def assess(ids,v,pose,relative):
    w=ids[-1];anchors=[j for j in ids[:-1] if v[j]]
    selected=[j for j in anchors if j in relative]
    fit=np.zeros(len(pose[w]))
    if not selected:return fit,0.,0,False
    gaps=[];errors=[]
    for j in selected:
        ref=relative[j]
        gaps.append(np.rad2deg(np.arccos(np.clip(ref[2,2],-1,1))))
        proposal=pose[j].transpose(0,2,1)@pose[w]
        errors.append(angle(ref.T@proposal))
    if v[w]:
        fit=(1/(1+(np.array(errors)/10.)**2)).mean(0)
    return fit,min(gaps),len(selected),len(selected)==len(anchors)
