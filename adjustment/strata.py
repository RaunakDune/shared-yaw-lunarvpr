"""Diagnostic only. Refit pure rotation links using upper or lower image features."""
import numpy as np
from pathlib import Path
import sweep_links as s
from multiprocessing import Pool
import hashlib

def subset(a,cut,upper):
    if a is None:return None
    rays,desc=a
    ok=rays[:,1]/rays[:,2]>cut
    if not upper:ok=~ok
    return rays[ok],desc[ok]

def sweep(ids):
    desc=[s.keypoints(images[i],f[i]) for i in ids]
    out=[]
    for i in range(len(ids)):
        for j in range(i+1,len(ids)):
            if min(j-i,len(ids)-j+i)>3:continue
            for k,(cut,up) in enumerate([(0.,True),(0.,False),(-.1,True)]):
                pair=s.match(subset(desc[i],cut,up),subset(desc[j],cut,up))
                if pair is not None:out.append(np.r_[k,ids[i],ids[j],pair])
    return out

if __name__=='__main__':
    for m in (15,16,17):
        images,f,_=s.d.data(m)
        assert hashlib.sha256(images.tobytes()).hexdigest()==str(np.load(f'evidence{m}.npz')['pixels'])
        labels=np.load('../dem_pose/labels.npz' if m==15 and Path('../dem_pose').exists() else '../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        ids=[]
        for p in np.unique(labels['pan']):
            ix=np.flatnonzero(labels['pan']==p)
            ids.append(ix[np.argsort(labels['frame'][ix])])
        with Pool(10) as pool:links=pool.map(sweep,ids)
        L=np.array([r for rows in links for r in rows]).reshape(-1,14)
        print(m,len(L),flush=True)
        np.savez_compressed(f'strata{m}.npz',links=L)
