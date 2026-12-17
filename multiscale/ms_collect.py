"""Run from dense/ on Linux. All five positions share one pixel batch."""
import sys,hashlib,time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0,'.')
import measure as d
from measure import cv2,blur,N,lights
from scipy.ndimage import shift

offsets=[(0,0),(0,60),(60,0),(0,-60),(-60,0)]

def features(view,other,feat):
    depth,rim,norm=view
    M,G,I=feat
    mask=M*cv2.erode((depth>0).astype('f'),np.ones((9,9),'f'))
    # Range sensitivity and agreement of first intersections across DEM scales.
    r=np.minimum(depth,other)
    rel=(r/(r+300.))*np.exp(-abs(np.log((depth+1)/(other+1))))
    jumps=abs(np.diff(np.log(np.maximum(depth,1)),axis=0,prepend=np.log(np.maximum(depth[:1],1))))
    edge=blur(np.clip((jumps-.22)/.8,0,1)*mask,.95)*mask
    cr=blur(rim,.9)*mask
    sh=np.sqrt(np.maximum(norm.reshape(-1,3)@lights,0)).reshape(N,N,16)*mask[...,None]
    def smooth(s):
        return blur(sh,s)/np.maximum(blur(mask,s)[...,None],.01)
    pred=((smooth(.8)-smooth(3))*mask[...,None]).reshape(-1,16)
    q=(I*mask).ravel()
    sq=pred*pred
    def scores(w):
        def contrast(t):
            return (t*w*G).sum()/((t*w).sum()+15)
        u=w.ravel()
        corr=((q*u)@pred)/np.sqrt(((q*u)@q+1000)*(u@sq+.1))
        return [contrast(edge),contrast(cr),*corr]
    return [scores(np.ones_like(mask)),scores(rel)]

def worker(pair):
    j,k=pair
    x,y=offsets[k]
    z,step,h=d.tr.grid(j)
    if h is not None and k:
        # Recenter both grids to use the correct 2 m eye-height sample on A15.
        h=shift(h,(y/2,-x/2),order=1,mode='nearest')
        z=shift(z,(y/step,-x/step),order=1,mode='nearest')
        x=y=0
    fine=d.tr.Surface(z,step,h,x,y)
    smooth=d.tr.Surface(blur(z,1.8),step,None if h is None else blur(h,12),x,y)
    a=np.zeros((len(E),2,2,18),'f')
    for i in np.flatnonzero(vis>=.1):
        p=P[i,j,k,1:]
        v=fine.view(p,focals[i],N)
        u=smooth.view(p,focals[i],N)
        a[i,0]=features(v,u[0],feats[i])
        a[i,1]=features(u,v[0],feats[i])
    return a

def collect(m):
    global P,vis,E,feats,focals
    start=time.time()
    d.tr.setup(m)
    images,focals,T=d.data(m)
    pixels=hashlib.sha256(images.tobytes()).hexdigest()
    old=np.load(f'evidence{m}.npz')
    assert str(old['pixels'])==pixels
    E=np.stack([d.tr.extract(x) for x in images])
    vis=E[:,:,1].mean(1)
    feats=[d.features(x,e) for x,e in zip(images,E)]
    tag='block' if m<8 else 'photo'
    bank=np.load(f'../probabilistic_dem/{tag}{m}.npz')['bank'][:,:,0]
    assert np.allclose(bank[:,0],T,atol=.001)
    P=np.empty((len(E),len(T),5,4))
    P[:,:,0,0]=old['sky']
    P[:,:,0,1:]=old['pose']
    for f in np.unique(focals):
        sel=focals==f
        for k in range(1,5):
            a=d.run(bank[:,k,:,None],E[sel],f)
            b=a[...,0].argmax(2)
            i,j=np.indices(b.shape)
            P[sel,:,k]=np.concatenate([a[i,j,b,:1],b[...,None]*.5,a[i,j,b,1:3]],2)
            del a
    print(m,'positions',time.time()-start,flush=True)
    with Pool(12) as pool:
        A=np.stack(pool.map(worker,[(j,k) for j in range(len(T)) for k in range(5)],chunksize=1),1)
    A=A.reshape(len(E),len(T),5,2,2,18)
    assert np.isfinite(A).all() and np.isfinite(P).all()
    assert np.allclose(A[:,:,0,0,0,:2],old['views'][:,:,0,:2],atol=1e-5)
    assert np.allclose(A[:,:,0,0,0,2:].max(2),old['views'][:,:,0,2],atol=1e-5)
    np.savez_compressed(f'ms{m}.npz',pose=P,ground=A,vis=vis,pixels=pixels)
    print(m,'done',time.time()-start,flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        if m>=15:
            from ms_eval import verify
            verify()
        collect(m)
