"""Build tracks from processed scans. Run in dense/ on Linux after freeze."""
from multiprocessing import Pool
import hashlib
from pathlib import Path
import numpy as np
import sweep_links as s
cv2=s.cv2

def sweep(ids):
    index={i:k for k,i in enumerate(ids)}
    desc=[s.keypoints(images[i],f[i]) for i in ids]
    pairs=[]
    for row in links:
        if row[0] not in index or row[1] not in index:continue
        i,j=index[row[0]],index[row[1]]
        if desc[i] is None or desc[j] is None:continue
        a,x=desc[i]
        b,y=desc[j]
        hits=cv2.BFMatcher().knnMatch(x,y,k=2)
        R=row[4:].reshape(3,3)
        keep=[]
        for u,v in hits:
            h,k=u.queryIdx,u.trainIdx
            if u.distance>=.78*v.distance:continue
            if np.linalg.norm(a[h]-b[k])<.04:continue
            # Broad angular gate around the archived rotation, allowing parallax.
            if np.linalg.norm(a[h]@R-b[k])>.15:continue
            keep.append((u.distance/v.distance,i,h,j,k))
        used=set()
        for pair in sorted(keep):
            _,_,h,_,k=pair
            loc=tuple(np.rint(a[h]*1000).astype(int))
            if loc in used:continue
            pairs.append(pair)
            used.add(loc)
            if len(used)==60:break
    # Union consistent observations, at most one keypoint per camera.
    lookup={};tracks={}
    def get(i,h):
        key=(i,*np.rint(desc[i][0][h]*1000).astype(int))
        if key not in lookup:
            lookup[key]=key
            tracks[key]={i:key}
        return lookup[key],key
    rays={}
    for _,i,h,j,k in sorted(pairs):
        a,q=get(i,h);b,r=get(j,k)
        rays[q]=desc[i][0][h];rays[r]=desc[j][0][k]
        if tracks[a].keys() & tracks[b].keys():continue
        for node in tracks[b].values():lookup[node]=a
        tracks[a].update(tracks.pop(b))
    rows=[]
    for t,track in enumerate(v for v in tracks.values() if len(v)>=2):
        for i,node in sorted(track.items()):rows.append(np.r_[i,t,rays[node]])
    return np.array(rows).reshape(-1,5)

def process(m):
    global images,f,links
    images,f,_=s.d.data(m)
    checksum=hashlib.sha256(images.tobytes()).hexdigest()
    source=np.load(f'links{m}.npz')
    assert checksum==str(source['pixels'])
    links=source['links']
    d=np.load('../dem_pose/labels.npz' if m==15 and Path('../dem_pose').exists() else '../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    groups=[]
    for label in np.unique(d['pan']):
        ix=np.flatnonzero(d['pan']==label)
        groups.append(ix[np.argsort(d['frame'][ix])])
    with Pool(8) as pool:records=pool.map(sweep,groups)
    np.savez_compressed(f'tracks{m}.npz',*records,pixels=checksum)
    print(m,'rays',sum(map(len,records)),flush=True)

if __name__=='__main__':
    for m in (15,16,17):process(m)
