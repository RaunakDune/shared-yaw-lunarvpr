"""Independent detections and mutual RootSIFT proposals. Run from dense/."""
import sys,hashlib
sys.path.insert(0,'.')
from pathlib import Path
from multiprocessing import Pool
import numpy as np,cv2
import measure as d
cv2.setNumThreads(1)
out=Path('../appearance')

def detect(i):
    image=frames[i]
    mask=np.zeros_like(image)
    mask[10:-10,10:-10]=255
    k,a=cv2.SIFT_create(nfeatures=520,contrastThreshold=.009).detectAndCompute(image,mask)
    if a is None:return np.empty((0,3)),np.empty((0,128),'f')
    xy=np.array([p.pt for p in k])
    # One orientation per 2-pixel cell.
    ix=np.sort(np.unique(np.rint(xy/2),axis=0,return_index=True)[1])
    u,v=xy[ix].T
    r=np.c_[u-255.5,255.5-v,np.full(len(ix),f[i])]
    r/=np.linalg.norm(r,axis=1,keepdims=True)
    return r,np.sqrt(a[ix]/np.maximum(a[ix].sum(1,keepdims=True),1e-9))

def match(pair):
    i,j=pair
    x,p=desc[i];y,q=desc[j]
    if min(len(x),len(y))<2:return []
    matcher=cv2.BFMatcher()
    forward=matcher.knnMatch(p,q,k=2)
    backward=matcher.knnMatch(q,p,k=2)
    keep=[]
    for a,b in forward:
        u,v=a.queryIdx,a.trainIdx
        c,h=backward[v]
        if c.trainIdx!=u or min(b.distance,h.distance)<1e-6:continue
        ratio=a.distance/min(b.distance,h.distance)
        # Exclude repeated sensor/film coordinates.
        if ratio>.91 or np.linalg.norm(x[u,:2]/x[u,2]*f[i]-y[v,:2]/y[v,2]*f[j])<16:continue
        keep.append((ratio,u,v,a.distance))
    if not keep:return []
    ratio,u,v,dist=np.array(sorted(keep)[:40]).T
    u=u.astype(int);v=v.astype(int)
    def angles(a):return np.linalg.norm(a[:,None]-a,axis=2)
    A=angles(x[u]);B=angles(y[v])
    votes=((A>.025)&(abs(A-B)<.009+.06*A)).sum(1)
    return np.c_[np.full(len(u),i),np.full(len(u),j),u,v,x[u],y[v],ratio,dist,votes]

def collect(m):
    global frames,f,desc
    if m<8:
        frames=np.load(out/f'frames{m}.npy')
        f=np.full(len(frames),d.tr.F)
        pan=np.arange(len(f))//12
    else:
        frames,f,_=d.data(m)
        lab='../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz'
        pan=np.load(lab)['pan']
    digest=hashlib.sha256(frames.tobytes()).hexdigest()
    assert digest==str(np.load(f'links{m}.npz')['pixels'])
    with Pool(6) as pool:desc=pool.map(detect,range(len(f)))
    cv2.setRNGSeed(230)
    sample=np.concatenate([q[:48] for x,q in desc])
    centers=cv2.kmeans(sample,128,None,(cv2.TERM_CRITERIA_MAX_ITER,12,0),1,cv2.KMEANS_RANDOM_CENTERS)[2]
    def encode(q):
        if not len(q):return np.zeros(128)
        return np.sqrt(np.bincount([v.trainIdx for v in cv2.BFMatcher().match(q,centers)],minlength=128))
    h=np.stack([encode(q) for _,q in desc])
    h-=h.mean(0)
    h/=np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-8)
    sim=h@h.T
    sim[pan[:,None]==pan]=-np.inf
    pairs={tuple(sorted((i,int(j)))) for i,row in enumerate(sim) for j in np.argsort(-row)[:10]}
    if m<8:
        pairs.update((i,j) for i in range(len(f)) for j in range(i+1,len(f)) if i//12==j//12)
    with Pool(6) as pool:rows=pool.map(match,sorted(pairs))
    a=np.concatenate([r for r in rows if len(r)])
    count=np.array([len(q) for _,q in desc])
    np.savez_compressed(out/f'features{m}.npz',matches=a,h=h,count=count,pixels=digest,frames=len(f),pairs=len(pairs))
    print(m,len(f),sum(count),len(pairs),len(a),flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):collect(m)
