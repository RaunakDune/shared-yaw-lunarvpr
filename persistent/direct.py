"""Supplementary dense/ run. Attempt every requested sparse Apollo pair directly."""
import sys
sys.path[:0]=['../verify','../semantic','.']
import measure_rotation as base
from measure_rotation import tr,s,np,Pool,Path,hashlib
for m in (15,16,17):
    tr.setup(m)
    base.images,base.focal,_=s.d.data(m)
    ref=np.load(f'../semantic/scene{m}.npz')
    base.grids=ref['grids'][0]
    assert hashlib.sha256(base.images.tobytes()).hexdigest()==str(ref['pixels'])
    lab=np.load('../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    out={}
    for k,p in enumerate(np.unique(lab['pan'])):
        g=np.flatnonzero(lab['pan']==p)
        g=g[np.argsort(lab['frame'][g])]
        ix=np.rint(np.arange(6)*len(g)/6).astype(int)
        with Pool(6) as pool:f=pool.map(base.features,g[ix])
        out[str(k)]=np.stack([np.r_[a,b,x] for i,(a,b) in enumerate(zip(ix,ix[1:]))
                 if (x:=s.match(f[i],f[i+1])) is not None]+[np.zeros(13)])[:-1]
    np.savez_compressed(f'../persistent/direct{m}.npz',**out)
    print(m,sum(map(len,out.values())))
