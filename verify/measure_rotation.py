"""Run in dense/ on the source image archive. No map-based attitudes in matching."""
import sys,hashlib,importlib.util
sys.path[:0]=['../semantic','../cast_shadow','.']
import collect as masks
import sweep_links as s
from sweep_links import cv2,np,Path,Pool
from measure import tr
out=Path('../verify')
def features(i):
    mask=masks.mask_grid(grids[i],'grid')
    im=cv2.inpaint(images[i],mask,3,cv2.INPAINT_NS)
    # Local contrast normalization for shadowed texture.
    x=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(im)
    feat=s.keypoints(x,focal[i])
    if feat is None:return None
    ray,desc=feat
    u,v=np.rint(ray[:,:2]/ray[:,2,None]*[1,-1]*focal[i]+255.5).astype(int).T
    keep=cv2.dilate(mask,np.ones((9,9),'uint8'))[v.clip(0,511),u.clip(0,511)]==0
    return ray[keep],desc[keep]
def pairs(g):
    L=[]
    for i in range(len(g)):
        for j in range(i+1,len(g)):
            if min(j-i,len(g)-j+i)>2:continue
            p=s.match(desc[g[i]],desc[g[j]])
            if p is not None:L.append(np.r_[i,j,p])
    return np.array(L).reshape(-1,13)
def render(j):return polar.query(j)[0]
def run(name):
    global images,grids,focal,desc,polar
    m=int(name[1:])
    if m in range(8,12):
        path=Path('..')/dict(t='orientation',p='visibility',f='confirm')[name[0]]
        spec=importlib.util.spec_from_file_location('polar',path/'polar.py')
        polar=importlib.util.module_from_spec(spec);spec.loader.exec_module(polar)
        polar.region=m;polar.solar=polar.setup(m)
        with Pool(6) as pool:frames=pool.map(render,range(12))
        images=np.concatenate(frames).transpose(1,0,2,3).reshape(-1,512,512)
        checksum=np.load(path/f'query{m}.npz')['pixels']
    elif m<8:
        raw=np.load(f'../semantic/light{m}.npy')
        images=(raw if m%2==0 else raw[m//2]).reshape(-1,512,512)
        checksum=np.load(f'../semantic/scene{m}.npz')['pixels']
        assert hashlib.sha256(raw.tobytes()).hexdigest()==str(checksum)
    else:
        tr.setup(m)
        images,focal,_=s.d.data(m)
        ref=np.load(f'../semantic/scene{m}.npz')
        grids=ref['grids'][0];checksum=ref['pixels']
        lab=np.load('../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[]
        for p in np.unique(lab['pan']):
            g=np.where(lab['pan']==p)[0]
            groups.append(g[np.argsort(lab['frame'][g])])
    if m<15:
        groups=np.arange(len(images)).reshape(-1,12)
        focal=np.full(len(images),tr.F)
        grids=np.tile([255.5,255.5,tr.F/6,-1],(len(images),1))
    digest=hashlib.sha256(images.tobytes()).hexdigest()
    if m>=8:assert digest==str(checksum),name
    with Pool(6) as pool:desc=pool.map(features,range(len(images)))
    with Pool(6) as pool:L=pool.map(pairs,groups)
    np.savez_compressed(out/f'rotation_{name}.npz',pixels=checksum,digest=digest,lengths=list(map(len,groups)),
        **{str(i):r for i,r in enumerate(L)})
    print(name,len(images),sum(map(len,L)),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
