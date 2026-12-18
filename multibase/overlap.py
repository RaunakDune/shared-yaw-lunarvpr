"""Blind cross-panorama pair proposal from local descriptors. Run beside sweep_links.py."""
import numpy as np
import sweep_links as s
from pathlib import Path
from multiprocessing import Pool
import hashlib
cv=s.cv2

def features(i):
    return s.keypoints(frames[i],f[i])

def verify(pair):
    i,j=pair
    if desc[i] is None or desc[j] is None:return []
    x,p=desc[i];y,q=desc[j]
    a=cv.BFMatcher().knnMatch(p,q,k=2)
    rev=cv.BFMatcher().match(q,p)
    keep={}
    for v,w in a:
        if v.distance>=.76*w.distance or rev[v.trainIdx].trainIdx!=v.queryIdx:continue
        u,t=x[v.queryIdx],y[v.trainIdx]
        if np.linalg.norm(u-t)<.035:continue
        keep[tuple(np.round(u,3))]=np.r_[i,j,u,t]
    if len(keep)<14:return []
    return list(keep.values())

if __name__=='__main__':
    out={}
    for m in [15,16,17]:
        frames,f,_=s.d.data(m)
        assert hashlib.sha256(frames.tobytes()).hexdigest()==str(np.load(f'links{m}.npz')['pixels'])
        path='../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz'
        pan=np.load(path)['pan']
        with Pool(4) as pool:desc=pool.map(features,range(len(f)))
        # Visual word histogram and spatially pooled RootSIFT for candidate generation.
        sample=np.concatenate([a[1][:60] for a in desc if a is not None])
        cv.setRNGSeed(71)
        center=cv.kmeans(sample,256,None,(cv.TERM_CRITERIA_MAX_ITER,10,0),1,cv.KMEANS_RANDOM_CENTERS)[2]
        def enc(a):
            if a is None:return np.zeros(256)
            return np.sqrt(np.bincount([k.trainIdx for k in cv.BFMatcher().match(a[1],center)],minlength=256))
        h=np.stack(list(map(enc,desc)))
        h=s.norm(h-h.mean(0))
        sim=h@h.T
        sim[pan[:,None]==pan]=-np.inf
        pairs=set()
        for i,row in enumerate(sim):
            for j in np.argsort(-row)[:6]:pairs.add(tuple(sorted([i,int(j)])))
        with Pool(4) as pool:matches=pool.map(verify,sorted(pairs))
        out[str(m)]=np.array([v for pair in matches for v in pair]).reshape(-1,8)
        print(m,len(pairs),sum(bool(a) for a in matches),len(out[str(m)]))
    np.savez_compressed('overlap.npz',**out)
