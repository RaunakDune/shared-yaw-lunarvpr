"""Run beside dense/terrain.py on the original DEM archive."""
import numpy as np
import terrain as tr
import cv2

out={}
def cut(z,step):
    n=len(z)//2
    k=int(np.ceil(240/step))
    return z[n-k:n+k+1,n-k:n+k+1].astype('f')

for m in [*range(8),15,16,17]:
    tr.setup(m)
    maps=[]
    queries=[]
    for j in range(len(tr.positions)):
        z,step,near=tr.grid(j)
        maps.append(cut(near,2) if near is not None else cut(z,step))
        if m<8:
            rng=np.random.default_rng(812730+100*m+j)
            dx,dy=rng.normal(0,30,2)
            sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
            length=rng.uniform(120,550)
            noise=cv2.GaussianBlur(rng.normal(size=z.shape).astype('f'),(0,0),length/(step*np.sqrt(2)))
            queries.append(cut(z+noise*sd/noise.std(),step))
    out[str(m)]=np.stack(maps)
    if queries:out['q'+str(m)]=np.stack(queries)
    print(m,out[str(m)].shape,flush=True)
np.savez_compressed('surface_tiles.npz',**out)
