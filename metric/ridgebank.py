"""Run in dense/ on the archive host. Compress running terrain silhouettes by range."""
import terrain as tr
import numpy as np
from scipy.ndimage import map_coordinates
import cv2
from multiprocessing import Pool

def trace(z,step,x,y):
    mid=len(z)//2
    eye=map_coordinates(z,[[mid-y/step],[mid+x/step]],order=1)[0].item()+1.6
    stop=32000 if step==80 else 45000
    knots=np.geomspace(110,stop,40)
    d=np.unique(np.r_[knots,np.arange(110,stop,step)])
    idx=np.searchsorted(d,knots)
    t=np.arange(720)[:,None]*np.pi/360
    h=map_coordinates(z,[mid-(y+np.cos(t)*d)/step,mid+(x+np.sin(t)*d)/step],order=1).astype(float)
    theta=np.arctan2((tr.R+h)*np.cos(d/tr.R)-tr.R-eye,(tr.R+h)*np.sin(d/tr.R))
    grid=np.maximum.accumulate(theta,axis=1)[:,idx]
    assert np.isfinite(grid).all() and abs(grid).max()<3.27
    return np.rint(grid*10000).astype('<i2'),eye

def site(j):
    z,step,_=tr.grid(j)
    bank,heights=zip(*(trace(z,step,x,y) for x,y in [(0,0),(0,60),(60,0),(0,-60),(-60,0)]))
    query=None
    if m<8:
        rng=np.random.default_rng(812730+100*m+j)
        x,y=rng.normal(0,30,2)
        sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
        length=rng.uniform(120,550)
        noise=cv2.GaussianBlur(rng.normal(size=z.shape).astype('f'),(0,0),length/(step*np.sqrt(2)))
        query=trace(z+noise*sd/noise.std(),step,x,y)[0]
    return np.stack(bank),heights,query

if __name__=='__main__':
    out={}
    for m in [*range(8),15,16,17]:
        tr.setup(m)
        with Pool(3) as pool:bank,h,q=zip(*pool.map(site,range(len(tr.positions))))
        out[str(m)]=np.stack(bank)
        out['h'+str(m)]=np.array(h)
        out['ll'+str(m)]=np.array(tr.positions)[:,2:4] if m<8 else np.array(tr.positions)[:,:2]
        if m<8:out['q'+str(m)]=np.stack(q)
        print(m,flush=True)
    np.savez_compressed('ridgebank.npz',**out)
