"""Run in dense/ with ../joint/collect.py on Linux."""
import sys, hashlib, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0,'.')
import measure as d
from render_joint import ground
from scipy.ndimage import uniform_filter,map_coordinates
K=5

def coarse(h,spacing):
    if spacing==2:return h
    # Odd block widths keep the station at a cell center.
    n=spacing//2
    assert n%2 and 900%n==0
    a=uniform_filter(h.astype(float),size=n,mode='reflect')[::n,::n]
    q=np.arange(len(h))/n
    return map_coordinates(a,np.broadcast_arrays(q[:,None],q),order=1).astype('f')

def modes(T):
    result=np.empty((len(E),len(T),K,4))
    for f in np.unique(focals):
        sel=focals==f
        a=d.run(T[:,:,None],E[sel],f)
        i,j=np.indices(a.shape[:2])
        score=a[...,0].copy()
        for k in range(K):
            b=score.argmax(2)
            result[sel,:,k]=np.concatenate([a[i,j,b,:1],b[...,None]*.5,a[i,j,b,1:3]],2)
            score[i[...,None],j[...,None],(b[...,None]+np.arange(-11,12))%720]=-np.inf
    return result

def station(j):
    z,step,h=d.tr.grid(j)
    if h is not None:h=coarse(h,spacing)
    surf=d.tr.Surface(z,step,h)
    a=np.zeros((len(E),K,18),'f')
    for i in np.flatnonzero(vis>=.1):
        for k,p in enumerate(P[i,j]):
            a[i,k]=ground(surf,p[1:],focals[i],feats[i])
    return a

def run(m):
    global E,vis,feats,focals,P,spacing
    start=time.time()
    d.tr.setup(m)
    images,focals,T=d.data(m)
    pixels=hashlib.sha256(images.tobytes()).hexdigest()
    old=np.load(f'evidence{m}.npz')
    assert pixels==str(old['pixels'])
    E=np.stack([d.tr.extract(x) for x in images])
    vis=E[:,:,1].mean(1)
    feats=[d.features(x,e) for x,e in zip(images,E)]
    P=modes(T)
    assert np.allclose(P[:,:,0,0],old['sky']) and np.allclose(P[:,:,0,1:],old['pose'])
    print(m,'poses',time.time()-start,flush=True)
    for spacing in ([2,10,30,50] if m==15 else [2]):
        with Pool(9) as pool:A=np.stack(pool.map(station,range(len(T))),1)
        assert np.isfinite(A).all()
        if spacing==2:
            assert np.allclose(A[:,:,0,:2],old['views'][:,:,0,:2],atol=1e-5)
            assert np.allclose(A[:,:,0,2:].max(2),old['views'][:,:,0,2],atol=1e-5)
        tag=str(m) if spacing==2 else f'15_{spacing}'
        np.savez_compressed(f'joint{tag}.npz',pose=P,ground=A,vis=vis,pixels=pixels)
        print(m,spacing,'done',time.time()-start,flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        if m>=15:
            from analysis_joint import verify
            verify()
        run(m)
