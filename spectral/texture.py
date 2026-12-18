"""Simulate fixed fine albedo across a pure rotation sweep."""
import numpy as np,cv2
from multiprocessing import Pool
import pan_sim as p
import sweep_links as s
from hashlib import sha256

def query(j):
    images,truth=p.query(j)
    rng=np.random.default_rng(31673+100*p.tr.mission+j)
    # At a fixed viewpoint ray direction indexes the visible surface point.
    texture=np.zeros((1024,4096),'f')
    for k,weight in ((1,.09),(2,.13),(5,.11),(13,.08)):
        a=rng.standard_normal((1024//k,4096//k),dtype=np.float32)
        texture+=weight*cv2.resize(a,(4096,1024),interpolation=cv2.INTER_CUBIC)
    x,y=np.meshgrid((np.arange(512)-255.5)/p.tr.F,(255.5-np.arange(512))/p.tr.F)
    rays=np.stack([x,y,np.ones_like(x)],-1)
    for i,row in enumerate(truth):
        a,b,c=np.moveaxis(rays@p.tr.rotation(*row[:3]).T,-1,0)
        u=np.arctan2(a,c)*4096/(2*np.pi)
        v=np.arctan2(b,np.hypot(a,c))*4096/(2*np.pi)
        t=cv2.remap(texture,u.astype('f'),v.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        images[i]=np.clip(images[i]*(1+t),0,255).astype('uint8')
    return images

def make(m):
    p.tr.setup(m)
    with Pool(8) as pool:s.imgs=np.concatenate(pool.map(query,range(12)))
    s.focals=np.full(144,p.tr.F)
    ids=np.arange(144).reshape(12,12)
    with Pool(8) as pool:links=pool.map(s.sweep,ids)
    L=np.array([r for rows in links for r in rows]).reshape(-1,13)
    edge=np.stack([p.tr.extract(im) for im in s.imgs])
    print(m,len(L),[len(v) for v in links],flush=True)
    np.savez_compressed(f'texture{m}.npz',links=L,edge=edge,pixels=sha256(s.imgs.tobytes()).hexdigest())

if __name__=='__main__':
    for m in range(8):make(m)
