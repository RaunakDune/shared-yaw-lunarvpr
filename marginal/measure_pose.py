"""Run in dense/ on Joshi. Re-extract all observations from masked images."""
import sys,hashlib
from pathlib import Path
sys.path[:0]=['../semantic','.']
sys.path.append(str(Path.home()/'despina/venv/lib/python3.11/site-packages'))
from multiprocessing import Pool
import collect as c
import sweep_links as s
import extract_tracks as tracks
import overlap as cross
from measure import cv2,tr
import numpy as np

out=Path('../marginal')
def features(i):
    mask=c.mask_grid(c.grids[i],'grid')
    image=cv2.inpaint(c.images[i],mask,3,cv2.INPAINT_NS)
    r=s.keypoints(image,c.focals[i])
    if r is None:return None
    ray,desc=r
    u,v=np.rint(ray[:,:2]/ray[:,2,None]*[1,-1]*c.focals[i]+255.5).astype(int).T
    good=cv2.dilate(mask,np.ones((9,9),'uint8'))[v.clip(0,511),u.clip(0,511)]==0
    if sum(good)<4:return None
    return ray[good],desc[good]

def cached(i,f):return descriptors[i]
def station(j):
    surf=tr.Surface(*tr.grid(j))
    result=np.zeros((len(P),3,2),'f')
    for i in np.flatnonzero(vis>=.1):
        for k in range(3):
            depth=surf.view(P[i,j,k,1:],c.focals[i],c.N)
            result[i,k]=np.array(c.compare(depth,*feat[i]))[:,0]
    return result

def measure(m):
    global descriptors,P,vis,feat
    ref=np.load(f'../semantic/scene{m}.npz')
    tr.setup(m)
    k=m//2 if m<8 else 0
    if m<8:
        c.images=np.load(f'../semantic/light{m}.npy',mmap_mode='r')[k]
        c.focals=np.full(144,tr.F)
        c.grids=np.tile([255.5,255.5,tr.F/6,-1],(144,1))
        groups=np.arange(144).reshape(12,12)
    else:
        c.images,c.focals,_=s.d.data(m)
        assert hashlib.sha256(c.images.tobytes()).hexdigest()==str(ref['pixels'])
        c.grids=ref['grids'][0]
        lab=np.load('../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[]
        for p in np.unique(lab['pan']):
            ix=np.flatnonzero(lab['pan']==p)
            groups.append(ix[np.argsort(lab['frame'][ix])])
    n=len(c.images)
    c.kinds=['grid']*n
    with Pool(6) as pool:
        rows=pool.map(c.photo,range(n))
        descriptors=pool.map(features,range(n))
    edge=np.stack([v[0] for v in rows])
    feat=[v[1:] for v in rows]
    vis=edge[:,:,1].mean(1)
    np.testing.assert_allclose(vis,ref['vis'][k],atol=1e-5)
    s.imgs=tracks.images=np.arange(n)
    s.focals=tracks.f=c.focals
    original=s.keypoints
    s.keypoints=cached
    with Pool(6) as pool:links=pool.map(s.sweep,groups)
    L=np.array([r for g in links for r in g]).reshape(-1,13)
    name='block' if m<8 else 'photo'
    bank=np.load(f'../probabilistic_dem/{name}{m}.npz')['bank'][:,:,0]
    P=np.zeros((n,len(bank),3,4),'f')
    def solve(j):
        full=np.zeros((n,len(bank),48,4),'f')
        for f in np.unique(c.focals):
            ids=np.flatnonzero((c.focals==f)&(vis>=.1))
            for start in range(0,len(ids),96):
                ix=ids[start:start+96]
                a=c.d.run(bank[:,j,:,None],edge[ix],f)
                z=a[...,0]
                top=np.argsort(-z,axis=2,kind='stable')[:,:,:24]
                sectors=z.reshape(*z.shape[:2],24,30).argmax(3)+30*np.arange(24)
                t=np.concatenate([top,sectors],2)
                b=np.take_along_axis(a,t[...,None],axis=2)
                full[ix]=np.concatenate([b[...,:1],t[...,None]*.5,b[...,1:3]],3)
                if j==0:
                    b=z.copy()
                    for q in range(3):
                        t=b.argmax(2)
                        v=np.take_along_axis(a,t[:,:,None,None],axis=2)[:,:,0]
                        P[ix,:,q]=np.stack([v[...,0],t*.5,v[...,1],v[...,2]],2)
                        np.put_along_axis(b,(t[:,:,None]+np.arange(-14,15))%720,-np.inf,axis=2)
        return np.rint(full*[500,2,500,500]).astype('int16')
    zero=solve(0)
    np.testing.assert_allclose(P[:,:,0],ref['pose'][k],atol=.001)
    with Pool(6) as pool:B=np.stack(pool.map(station,range(len(bank))),1)
    np.testing.assert_allclose(B[:,:,0,0],ref['feature'][k,:,:,0,0],atol=1e-5)
    print('boundary',m,len(L),flush=True)
    np.savez_compressed(out/f'input{m}.npz',edge=edge,f=c.focals,L=L,P=P,B=B,k=k)
    if m>=15:
        tracks.links=L
        with Pool(6) as pool:records=pool.map(tracks.sweep,groups)
        cross.desc=descriptors
        sample=np.concatenate([d[1][:60] for d in descriptors if d is not None])
        cv2.setRNGSeed(71)
        center=cv2.kmeans(sample,256,None,(cv2.TERM_CRITERIA_MAX_ITER,10,0),1,cv2.KMEANS_RANDOM_CENTERS)[2]
        def enc(d):
            if d is None:return np.zeros(256)
            return np.sqrt(np.bincount([v.trainIdx for v in cv2.BFMatcher().match(d[1],center)],minlength=256))
        h=np.stack([enc(d) for d in descriptors]);h=s.norm(h-h.mean(0))
        sim=h@h.T
        pan=lab['pan']
        sim[pan[:,None]==pan]=-np.inf
        pairs={tuple(sorted((i,int(j)))) for i,row in enumerate(sim) for j in np.argsort(-row)[:6]}
        with Pool(6) as pool:matches=pool.map(cross.verify,sorted(pairs))
        match=np.array([v for pair in matches for v in pair]).reshape(-1,8)
        proposals=np.stack([zero]+[solve(j) for j in range(1,5)],2)
        np.savez_compressed(out/f'input_bundle{m}.npz',*records,match=match,A=proposals)
        print('bundle',m,len(match),flush=True)
    s.keypoints=original

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):measure(m)
