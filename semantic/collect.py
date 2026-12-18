"""Run in dense/ with the original solver and terrain grids. CPU only."""
import sys,time,hashlib
sys.path.insert(0,'.')
from multiprocessing import Pool
from pathlib import Path
import numpy as np,cv2
import measure as d
from measure import tr
from film import lattice
cv2.setNumThreads(1)
out=Path('../semantic')
N=128
def blur(a,s):return cv2.GaussianBlur(a,(0,0),s)
def grad(a):return cv2.Sobel(a,-1,1,0,scale=.125),cv2.Sobel(a,-1,0,1,scale=.125)

def mask_grid(grid,kind):
    cx,cy,pitch,_=grid
    m=np.zeros((512,512),np.uint8)
    if kind!='raw':
        for x in range(-2,3):
            for y in range(-2,3):
                u,v=np.rint(np.array([cx,cy])+pitch*np.array([x,y])).astype(int)
                if kind=='shift':u+=29 if x<=0 else -29;v+=29 if y<=0 else -29
                cv2.circle(m,(u,v),15,255,-1)
    return m

def photo(i):
    f=focals[i];image=images[i]
    mask=mask_grid(grids[i],kinds[i])
    if mask.any():image=cv2.inpaint(image,mask,3,cv2.INPAINT_NS)
    edge=tr.extract(image)
    # No skyline support for locations close to a removed cross.
    near=cv2.dilate(mask,np.ones((13,13),np.uint8))
    edge[near[np.rint(edge[:,0]).astype(int).clip(0,511),18+5*np.arange(96)]>0,1]=0
    sky=np.interp(np.arange(N)*4+1.5,18+5*np.arange(96),edge[:,0])
    valid=(4*np.arange(N)[:,None]+1.5>sky+16)&(cv2.resize(mask,(N,N),interpolation=cv2.INTER_AREA)==0)
    valid=cv2.erode(valid.astype('f'),np.ones((7,7),np.uint8))
    valid[:4]=0;valid[-4:]=0;valid[:,:4]=0;valid[:,-4:]=0
    im=cv2.resize(image,(N,N),interpolation=cv2.INTER_AREA).astype('f')
    # Axial orientation: both contrast polarities have the same tensor.
    feat=np.zeros((N,N,3),'f')
    for s in (.8,1.8):
        a,b=grad(blur(im,s))
        power=a*a+b*b
        denom=power+blur(power,3.5)+1.5
        feat+=blur(np.stack([power,a*a-b*b,2*a*b],-1)/denom[...,None],1.15)
    return edge,valid,feat

def compare(view,valid,feat):
    depth,rim,norm=view
    ok=cv2.erode((depth>0).astype('f'),np.ones((7,7),np.uint8))
    # Range jumps trace occluding contours. Normal changes locate folds.
    a,b=grad(np.log(np.maximum(depth,1)))
    sq=a*a+b*b
    jump=np.clip((np.sqrt(sq)-.055)/.24,0,1)
    depth_axis=np.stack([a*a-b*b,2*a*b],-1)/(sq[...,None]+1e-8)
    u,v=grad(norm)
    xx,yy,xy=[np.einsum('ijk,ijk->ij',s,t) for s,t in [(u,u),(v,v),(u,v)]]
    fold=np.clip((np.sqrt(xx+yy)-.007)/.04,0,1)*(1-jump)
    fold_axis=np.stack([xx-yy,2*xy],-1)/(1e-8+(xx+yy)[...,None])
    # Local center-minus-surround compares against the same image texture.
    diff=feat-blur(feat,4.)
    transform_weight=ok*depth/(depth+180)
    def pool(w,axis=None):
        mag=diff[:,:,0]
        if axis is not None:mag=mag+np.einsum('ijk,ijk->ij',diff[:,:,1:],axis)
        w=w*valid*transform_weight
        return (mag*w).sum()/(w.sum()+12)
    def score(reverse):
        nonlocal transform_weight
        if reverse:transform_weight=transform_weight[:,::-1]
        def transform(w):return w[:,::-1] if reverse else w
        def axis(t):return t[:,::-1]*np.array([1,-1],'f') if reverse else t
        # Horizontal reflection keeps cos(2 theta) and negates sin(2 theta).
        return [pool(transform(jump),axis(depth_axis)),pool(transform(fold),axis(fold_axis)),
                pool(transform(rim)),pool(transform(jump+fold))]
    return score(False),score(True)

def station(j):
    z,step,near=tr.grid(j)
    surf=tr.Surface(z,step,near)
    scores=np.zeros((len(P),2,4),'f')
    for i in np.flatnonzero(vis>=.1):
        scores[i]=compare(surf.view(P[i,j,1:],focals[i],N),*feat[i])
    return scores,surf.count

def collect(m):
    global images,focals,kinds,P,vis,feat,grids
    t=time.time()
    tr.setup(m)
    if m<8:
        x=np.load(out/f'light{m}.npy',mmap_mode='r')
        names=['low','low_reverse','high','high_reverse']
        images=x.reshape(-1,512,512)
        focals=np.full(len(images),tr.F)
        grids=np.tile([255.5,255.5,tr.F/6,-1],(len(images),1))
        kinds=['grid']*len(images)
        T=np.load(f'../probabilistic_dem/block{m}.npz')['bank'][:,0,0]
        sun=np.load(out/f'sun{m}.npy')
    else:
        x,f,T=d.data(m)
        assert str(np.load(f'links{m}.npz')['pixels'])==hashlib.sha256(x.tobytes()).hexdigest()
        with Pool(6) as pool:
            found=iter(pool.map(lattice,[img for img,fl in zip(x,f) if fl==tr.F]))
        grid=[next(found) if fl==tr.F else (255.5,255.5,fl/6,-2) for fl in f]
        grids=np.tile(grid,(3,1))
        names=['grid','raw','shift']
        images=np.tile(x,(3,1,1));focals=np.tile(f,3)
        kinds=np.repeat(names,len(x));sun=np.empty(0)
    digest=hashlib.sha256(x.tobytes()).hexdigest()
    with Pool(6) as pool:rows=pool.map(photo,range(len(images)))
    edge=np.stack([a for a,b,c in rows])
    feat=[(b,c) for a,b,c in rows]
    vis=edge[:,:,1].mean(1)
    P=np.zeros((len(images),len(T),4),'f')
    for f in np.unique(focals):
        ids=np.flatnonzero((focals==f)&(vis>=.1))
        for start in range(0,len(ids),128):
            take=ids[start:start+128]
            a=d.run(T[:,:,None],edge[take],f)
            k=a[...,0].argmax(2)
            best=np.take_along_axis(a,k[:,:,None,None],axis=2)[:,:,0]
            P[take]=np.stack([best[...,0],k*.5,best[...,1],best[...,2]],2)
    print('poses',m,len(P),sum(vis>=.1),round(time.time()-t,2),flush=True)
    with Pool(6) as pool:S,counts=zip(*pool.map(station,range(len(T))))
    S=np.stack(S,1)
    assert np.isfinite(S).all() and np.isfinite(P).all()
    def reshape(a):return a.reshape(len(names),-1,*a.shape[1:])
    np.savez_compressed(out/f'scene{m}.npz',pose=reshape(P),feature=reshape(S),
        vis=reshape(vis),sun=sun,names=names,pixels=digest,rims=counts,**(dict(grids=reshape(grids)) if m>=15 else {} ))
    print('scored',m,round(time.time()-t,2),flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):collect(m)
