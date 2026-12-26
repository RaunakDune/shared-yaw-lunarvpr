"""Post hoc. Run in dense/ on the source image archive. Fits each pair's rotation from features at different depths below the skyline,
and from all features at rescaled focal lengths. python ../uncertain_motion/bands.py"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'verify'),str(ROOT/'persistent'),'../semantic','../cast_shadow','.']
src=(ROOT/'verify/measure_rotation.py').read_text().split('def render(j)')[0]
exec(src)
BANDS=[(-90,4),(4,9),(9,16),(16,60)]
KS=[1.,1.03,1.06,1.09,1.12,1.15]
def match(a,b):
    # as sweep_links.match, returning inliers
    x,p=a;y,q=b
    if min(len(x),len(y))<4:return None
    keep={}
    for t in cv2.BFMatcher().knnMatch(p,q,k=2):
        if len(t)<2:continue
        m,n=t
        if m.distance<.82*n.distance and np.linalg.norm(x[m.queryIdx]-y[m.trainIdx])>.04:
            if m.trainIdx not in keep or keep[m.trainIdx].distance>m.distance:keep[m.trainIdx]=m
    if len(keep)<4:return None
    return np.array([m.queryIdx for m in keep.values()]),np.array(list(keep))
def fit(x,y,need):
    if len(x)<need:return None
    i,j=np.triu_indices(len(x),1);dx=np.linalg.norm(x[i]-x[j],axis=1);dy=np.linalg.norm(y[i]-y[j],axis=1);take=np.flatnonzero((dx>.07)&(abs(dx-dy)<.008))
    if not len(take):return None
    if len(take)>400:take=np.random.default_rng(24).choice(take,400,replace=False)
    def basis(v):
        r=v[i[take]];t=s.norm(np.cross(r,v[j[take]]));return np.stack([r,np.cross(t,r),t],axis=2)
    R=basis(x)@basis(y).transpose(0,2,1);err=np.linalg.norm(x@R-y,axis=2);good=err[(err<.006).sum(1).argmax()]<.006
    for _ in range(3):
        if good.sum()<need:return None
        r=s.rot(x[good],y[good]);e=np.linalg.norm(x@r-y,axis=1);good=e<.006
    if good.sum()<need or np.linalg.norm(np.ptp(x[good],axis=0))<.09:return None
    return r,int(good.sum()),float(np.median(e[good]))
def below(i,ray):
    # degrees below the detected skyline in the same image column. Unknown skyline gives nan.
    yk,w=edge[i].astype(float).T;u=ray[:,0]/ray[:,2]*focal[i]+255.5;v=255.5-ray[:,1]/ray[:,2]*focal[i];c=18+5*np.arange(96);ok=w>=.1
    if ok.sum()<20:return np.full(len(ray),np.nan)
    line=np.interp(u,c[ok],yk[ok]);near=np.abs(u[:,None]-c[ok][None]).min(1)<15
    a=np.rad2deg(np.arctan((255.5-line)/focal[i])-np.arctan((255.5-v)/focal[i]));return np.where(near,a,np.nan)
def pan(g):
    n=len(g);out=[]
    for k in range(n):
        for st in (1,2):
            i,j=g[k],g[(k+st)%n]
            if desc[i] is None or desc[j] is None:continue
            m=match(desc[i],desc[j])
            if m is None:continue
            x,y=desc[i][0][m[0]],desc[j][0][m[1]];bx,by=below(i,x),below(j,y);b=(bx+by)/2
            for q,(lo,hi) in enumerate([(-90,90)]+BANDS):
                z=np.ones(len(x),bool) if q==0 else (b>=lo)&(b<hi)
                r=fit(x[z],y[z],5 if q==0 else 6)
                if r is not None:out.append(np.r_[k,(k+st)%n,st,q,r[1],r[2],r[0].ravel()])
    return np.array(out).reshape(-1,15)
def focal_scan(g):
    n=len(g);out=[]
    for a in range(n):
        i,j=g[a],g[(a+1)%n]
        if desc[i] is None or desc[j] is None:continue
        m=match(desc[i],desc[j])
        if m is None:continue
        for t,k in enumerate(KS):
            x,y=[s.norm(d[0][q]*np.array([1,1,k])) for d,q in [(desc[i],m[0]),(desc[j],m[1])]];r=fit(x,y,5)
            if r is not None:out.append(np.r_[a,(a+1)%n,1,10+t,r[1],r[2],r[0].ravel()])
    return np.array(out).reshape(-1,15)
if __name__=='__main__':
    for m in (15,16,17):
        tr.setup(m);images,focal,_=s.d.data(m);ref=np.load(f'../semantic/scene{m}.npz');grids=ref['grids'][0];edge=np.load(ROOT/f'marginal/input{m}.npz')['edge']
        assert hashlib.sha256(images.tobytes()).hexdigest()==str(ref['pixels'])
        lab=np.load('../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz');groups=[]
        for p in np.unique(lab['pan']):g=np.where(lab['pan']==p)[0];groups.append(g[np.argsort(lab['frame'][g])])
        with Pool(24) as pool:desc=pool.map(features,range(len(images)))
        with Pool(24) as pool:L=pool.map(pan,groups,chunksize=1)
        with Pool(24) as pool:L=[np.vstack([a,b]) for a,b in zip(L,pool.map(focal_scan,groups,chunksize=1))]
        np.savez_compressed(HERE/f'data/bands{m}.npz',lengths=[len(g) for g in groups],**{str(i):l for i,l in enumerate(L)});print(m,len(images),[int(sum((l[:,3]==q).sum() for l in L)) for q in range(5)],flush=True)
