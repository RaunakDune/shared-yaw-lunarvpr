"""Extract per-station evidence without using station labels or query metadata."""
import numpy as np,cv2,json,sys,time,hashlib
from pathlib import Path
from multiprocessing import Pool
import terrain as tr
sys.path.insert(0,'../transfer')
from solver_api import run

N=128
def blur(x,s):return cv2.GaussianBlur(x,(0,0),s)
def band(x):return blur(x,.8)-blur(x,3)
def grad(x):
    return cv2.magnitude(cv2.Sobel(x,cv2.CV_32F,1,0),cv2.Sobel(x,cv2.CV_32F,0,1))
def features(im,edge):
    img=cv2.resize(im,(N,N),interpolation=cv2.INTER_AREA).astype('f')
    lines=np.interp(np.arange(N)*4+1.5,np.arange(96)*5+18,edge[:,0])
    mask=(np.arange(N)[:,None]*4>lines+14).astype('f')
    mask[:,:4]=0;mask[:,-4:]=0;mask[-4:]=0
    g=grad(blur(img,.8))
    g=blur(np.log1p(g),1.15)
    contrast=g-blur(g,3)
    return mask,contrast,band(img).clip(-38,38)

lights=np.stack([tr.sun(a,e) for e in [10,25] for a in range(0,360,45)],1)
def ground(surf,pose,f,feat):
    d,rim,norm=surf.view(pose,f,N)
    M,G,I=feat
    mask=M*cv2.erode((d>0).astype('f'),np.ones((9,9),'f'))
    # A ridge is a jump in depth inside the terrain mask.
    jumps=np.abs(np.diff(np.log(np.maximum(d,1)),axis=0,prepend=np.log(np.maximum(d[:1],1))))
    ridge=np.clip((jumps-.22)/.8,0,1)*mask
    edge=blur(ridge,.95)*mask
    cr=blur(rim,.9)*mask
    nr=int((ridge>.25).sum())
    nc=int(((rim>.20)&(mask>0)).sum())
    def alignment(template):
        return (template*G).sum()/(template.sum()+15)
    # Bandpass comparisons against rendered low-Sun images under sixteen lights.
    # Masked normalized smoothing prevents the sky from leaking into these images.
    normal=norm.reshape(-1,3)@lights
    shade=np.sqrt(np.maximum(normal,0)).reshape(N,N,16)
    sh=shade*mask[...,None]
    def normblur(s):
        return blur(sh,s)/np.maximum(blur(mask,s)[...,None],.01)
    pred=(normblur(.8)-normblur(3))*mask[...,None]
    # Compare locally varying image intensity with the illuminated terrain.
    q=I*mask
    def ncc(p,q):
        p=p.reshape(-1,p.shape[-1])
        q=q.ravel()
        return (q@p)/np.sqrt((q@q+1000)*((p*p).sum(0)+.1))
    scores=ncc(pred,q)
    choice=scores.argmax()
    return [alignment(edge),alignment(cr),scores[choice],nr,nc,choice,mask.sum()]

def one_station(j):
    surf=tr.Surface(*tr.grid(j))
    a=np.zeros((len(images),2,7),'f')
    for i in range(len(images)):
        if vis[i]<.1:continue
        pose=poses[i,j]
        a[i,0]=ground(surf,pose,focals[i],feats[i])
        a[i,1]=ground(surf,pose+[90,0,0],focals[i],feats[i])
    return a,surf.count

def scan(args):
    frame,m=args
    if m is None:
        return cv2.imread(str(Path.home()/'apollo_bench/img'/(frame+'.png')),0)
    raw=cv2.imread(str(Path.home()/'despina/data/apollo_raw'/(frame+'.png')),cv2.IMREAD_UNCHANGED)
    if raw.ndim==3:raw=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    if raw.dtype==np.uint16:raw=(raw/257).astype('uint8')
    step=54/512
    inv=np.array(m)@np.array([[step,0,-255.5*step],[0,step,-255.5*step],[0,0,1]])
    return cv2.warpAffine(cv2.GaussianBlur(raw,(9,9),1.6),inv,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)

def data(m):
    if m<8:
        return np.load(f'sim{m}.npz')['images'],np.full(72,tr.F),np.load(f'../probabilistic_dem/block{m}.npz')['bank'][:,0,0]
    folder=Path('../dem_pose' if m==15 and Path('../dem_pose').exists() else '../TerrainPose' if m==15 else f'../apollo{m}')
    T=np.load(folder/'maps.npz')['merged' if m==15 else 'regional'][:,:,0]
    if m==15:
        frames=np.load(folder/'labels.npz')['frame']
        mats=[None]*len(frames)
        edges=np.load(folder/'observations.npz')['edge']
    else:
        d=np.load(folder/'validation.npz')
        frames=d['frame']
        calibration={r['frame']:r for r in map(json.loads,open(folder/'calibration.jsonl'))}
        mats=[calibration[frame]['matrix'] if ok else None for frame,ok in zip(frames,d['has'])]
        edges=d['nominal_edge'].copy()
        edges[d['has']]=d['film_edge']
    with Pool(5) as p:imgs=np.stack(p.map(scan,zip(frames,mats)))
    assert np.allclose(np.stack([tr.extract(i) for i in imgs]),edges,atol=.001)
    return imgs,np.array([tr.F if mat is None else 512*60/54 for mat in mats]),T

def process(m):
    global images,vis,poses,feats,focals
    start=time.time()
    tr.setup(m)
    images,focals,T=data(m)
    E=np.stack([tr.extract(x) for x in images])
    vis=E[:,:,1].mean(1)
    feats=[features(i,e) for i,e in zip(images,E)]
    poses=np.empty((len(E),len(T),3))
    sky=np.empty(poses.shape[:2])
    for f in np.unique(focals):
        sel=focals==f
        a=run(T[:,:,None],E[sel],f)
        k=a[...,0].argmax(2)
        best=np.take_along_axis(a,k[:,:,None,None],axis=2)[:,:,0]
        poses[sel]=np.stack([k*.5,best[...,1],best[...,2]],2)
        sky[sel]=best[...,0]
    print('poses',m,time.time()-start,flush=True)
    with Pool(4) as p:views,counts=zip(*p.map(one_station,range(len(T))))
    views=np.stack(views,1)
    assert np.isfinite(views).all()
    np.savez_compressed(f'evidence{m}.npz',sky=sky,pose=poses,vis=vis,views=views,craters=counts,
        pixels=hashlib.sha256(images.tobytes()).hexdigest())
    print(m,'done',time.time()-start,'candidates',sum(counts),flush=True)

if __name__=='__main__':
    groups=list(map(int,sys.argv[1:]))
    if max(groups)>=15:
        from evaluate import verify
        verify()
    for m in groups:process(m)
