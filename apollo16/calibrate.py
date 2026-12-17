"""Fit film-plane to scanner coordinates. The calibration worker receives only a frame ID."""
from pathlib import Path
import hashlib,cv2,json,numpy as np,sys
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter,median_filter
sys.path.insert(0,str(Path.home()/'despina/despina'))
from detect import locate_reseau_grid
cv2.setNumThreads(1)
def extract(I):
    # Dark sky followed by a bright surface. Confidence needs an actual positive contrast.
    a=gaussian_filter(I.astype('f'),1.2)
    u=np.arange(512)
    dark=np.minimum(np.median(a[:10],0),70)
    target=dark+np.clip((np.median(a[300:460],axis=0)-dark)*.38,24,68)
    edge=np.argmax(a>target,0)
    delta=np.arange(-6,9)
    row=np.clip(edge[None,:]+delta[:,None],5,503)
    contrasts=a[row+3,u]-a[row-3,u]
    j=row[contrasts.argmax(0),u]
    x=(a[j+4,u]-a[j-4,u])
    w=np.clip((x-16)/65,0,1)*np.clip((edge-4)/6,0,1)
    y=median_filter(j,size=5)
    w*=np.exp(-((y-j)/3.)**2)
    return np.stack((y,w),axis=1)[16:496].reshape(96,5,2).mean(1)

def fit(frame):
    src=Path.home()/'despina/data/apollo_raw'/(frame+'.png')
    if not src.exists():return None
    raw=cv2.imread(str(src),cv2.IMREAD_UNCHANGED)
    if raw.ndim==3:raw=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    if raw.dtype==np.uint16:raw=(raw/257).astype('uint8')
    g=locate_reseau_grid(raw)
    if g is None:return None
    h,w=raw.shape
    pos=np.stack((g['x'],g['y']),axis=1)
    # Matched filters vote for a lattice. Select the five rows/columns about the scan center.
    uv=np.rint((pos-[w/2,h/2])/g['p'])
    good=(abs(uv)<=2).all(1)
    idx=np.arange(good.sum())
    x=uv[good][idx]*10
    y=pos[good][idx]
    if len(x)<8:return None
    cv2.setRNGSeed(2026)
    mat,inlier=cv2.estimateAffine2D(x,y,ransacReprojThreshold=7)
    if mat is None:return None
    x=x[inlier.ravel()==1];y=y[inlier.ravel()==1]
    if len(x)<8 or np.any(np.ptp(x,axis=0)<20):return None
    X=np.c_[x,np.ones(len(x))]
    m=np.linalg.lstsq(X,y,rcond=None)[0].T
    scale=np.linalg.svd(m[:,:2],compute_uv=False)
    if scale[0]/scale[1]>1.05 or np.linalg.det(m[:,:2])<=0:return None
    # Exact leave-one-inlier-out least squares residuals conditional on detected grid.
    lev=np.diag(X@np.linalg.pinv(X))
    err=np.linalg.norm(X@m.T-y,axis=1)/np.maximum(1-lev,1e-8)
    if np.max(lev)>.95 or np.median(err)>5:return None
    step=54/512
    inv=m@np.array([[step,0,-255.5*step],[0,step,-255.5*step],[0,0,1]])
    view=cv2.warpAffine(cv2.GaussianBlur(raw,(9,9),1.6),inv,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    return dict(frame=frame,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),size=[w,h],matrix=m.tolist(),mm=x.tolist(),pixels=y.tolist(),residual=err.tolist(),edge=extract(view).tolist())
if __name__=='__main__':
    frames=sorted(set(f for p in json.load(open('pans_final.json')) if p['mission']==16 for f in p['frames']))
    print('available',sum((Path.home()/'despina/data/apollo_raw'/(f+'.png')).exists() for f in frames),len(frames))
    with Pool(5) as pool,open('calibration.jsonl','w') as fp:
        for frame,data in zip(frames,pool.imap(fit,frames)):
            print(json.dumps(data or {'frame':frame}),file=fp,flush=True)




