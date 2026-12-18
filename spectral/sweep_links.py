"""Run from dense/ alongside pan_sim and measure. No map matching."""
import sys,hashlib
from pathlib import Path
import numpy as np
import cv2
from multiprocessing import Pool
import measure as d
cv2.setNumThreads(1)

def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)

def keypoints(im,f):
    k,a=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.006).detectAndCompute(im,None)
    if a is None:return None
    u,v=np.array([p.pt for p in k]).T
    return norm(np.c_[u-255.5,255.5-v,np.full(len(k),f)]),np.sqrt(a/(a.sum(1,keepdims=True)+1e-8))

def rot(x,y):
    u,_,v=np.linalg.svd(x.T@y)
    u[:,-1]*=np.linalg.det(u@v)
    return u@v

def match(a,b):
    if a is None or b is None or min(len(a[0]),len(b[0]))<4:return None
    x,p=a
    y,q=b
    pairs=cv2.BFMatcher().knnMatch(p,q,k=2)
    keep={}
    for m,n in pairs:
        if m.distance<.82*n.distance and np.linalg.norm(x[m.queryIdx]-y[m.trainIdx])>.04:
            if m.trainIdx not in keep or keep[m.trainIdx].distance>m.distance:keep[m.trainIdx]=m
    if len(keep)<4:return None
    x=x[[m.queryIdx for m in keep.values()]]
    y=y[list(keep)]
    i,j=np.triu_indices(len(x),1)
    dx=np.linalg.norm(x[i]-x[j],axis=1)
    dy=np.linalg.norm(y[i]-y[j],axis=1)
    ok=(dx>.07)&(abs(dx-dy)<.008)
    take=np.flatnonzero(ok)
    if not len(take):return None
    if len(take)>400:take=np.random.default_rng(24).choice(take,400,replace=False)
    def basis(v):
        r=v[i[take]]
        t=norm(np.cross(r,v[j[take]]))
        return np.stack([r,np.cross(t,r),t],axis=2)
    R=basis(x)@basis(y).transpose(0,2,1)
    err=np.linalg.norm(x@R-y,axis=2)
    good=err[(err<.006).sum(1).argmax()]<.006
    for _ in range(3):
        if good.sum()<4:return None
        r=rot(x[good],y[good])
        e=np.linalg.norm(x@r-y,axis=1)
        good=e<.006
    if good.sum()<4 or np.linalg.norm(np.ptp(x[good],axis=0))<.09:return None
    return np.r_[good.sum(),np.median(e[good]),r.ravel()]

def sweep(ids):
    desc=[keypoints(imgs[i],focals[i]) for i in ids]
    out=[]
    for i in range(len(ids)):
        for j in range(i+1,len(ids)):
            if min(j-i,len(ids)-j+i)>3:continue
            pair=match(desc[i],desc[j])
            if pair is not None:out.append(np.r_[ids[i],ids[j],pair])
    return out

def collect(m):
    global imgs,focals
    if m<8:
        import pan_sim
        d.tr.setup(m)
        with Pool(8) as pool:imgs=np.concatenate([r[0] for r in pool.map(pan_sim.query,range(12))])
        focals=np.full(len(imgs),d.tr.F)
        ids=np.arange(len(imgs)).reshape(-1,12)
        ref=np.load(f'pset{m}.npz')
    else:
        imgs,focals,_=d.data(m)
        path='../dem_pose/labels.npz' if m==15 and Path('../dem_pose').exists() else '../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz'
        labels=np.load(path)
        ids=[]
        for p in np.unique(labels['pan']):
            ix=np.flatnonzero(labels['pan']==p)
            ids.append(ix[np.argsort(labels['frame'][ix])])
        ref=np.load(f'evidence{m}.npz')
    pixels=hashlib.sha256(imgs.tobytes()).hexdigest()
    assert str(ref['pixels'])==pixels
    with Pool(8) as pool:links=pool.map(sweep,ids)
    L=np.array([r for rows in links for r in rows]).reshape(-1,13)
    print(m,len(imgs),len(L),[len(v) for v in links],flush=True)
    np.savez_compressed(f'links{m}.npz',links=L,pixels=pixels)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):collect(m)
