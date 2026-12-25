"""Run from dense/ in the image archive, before GPU feature extraction."""
import sys,hashlib
sys.path[:0]=['../semantic','.']
import collect as c
from collect import cv2,tr,np,Pool,Path
out=Path('../morph_ot')
N=80
def photo(i):
    mask=c.mask_grid(grids[i],'grid')
    im=cv2.inpaint(images[i],mask,3,cv2.INPAINT_NS)
    edge=tr.extract(im)
    coord=(np.arange(N)+.5)*512/N-.5
    sky=np.interp(coord,18+5*np.arange(96),edge[:,0])
    ok=(coord[:,None]>sky+16)&(cv2.resize(mask,(N,N),interpolation=cv2.INTER_AREA)==0)
    return cv2.resize(im,(N,N),interpolation=cv2.INTER_AREA),ok
def render(j):
    surf=tr.Surface(*tr.grid(j))
    result=np.zeros((len(P),N,N,3),'int8')
    for i in np.where(valid)[0]:
        depth,_,norm=surf.view(P[i,j,1:],focals[i],N)
        result[i]=np.rint(127*norm*(depth>0)[...,None]).astype('int8')
    np.save(out/f'n{m}_{j}.npy',result)
def build(region):
    global images,grids,focals,P,m,valid
    m=region
    tr.setup(m)
    d=np.load(f'../semantic/scene{m}.npz')
    if m<8:
        raw=np.load(f'../semantic/light{m}.npy')
        assert hashlib.sha256(raw.tobytes()).hexdigest()==str(d['pixels'])
        ix=list(range(4)) if m%2==0 else [m//2]
        images=raw[ix].reshape(-1,512,512)
        grids=np.tile([255.5,255.5,tr.F/6,-1],(len(images),1))
        focals=np.full(len(images),tr.F)
    else:
        images,focals,_=c.d.data(m)
        assert hashlib.sha256(images.tobytes()).hexdigest()==str(d['pixels'])
        grids=d['grids'][0];ix=[0]
    P=d['pose'][ix].reshape(len(images),-1,4)
    valid=d['vis'][ix].reshape(-1)>=.1
    with Pool(6) as workers:
        im,ok=zip(*workers.map(photo,range(len(images))))
        workers.map(render,range(P.shape[1]))
    np.savez(out/f'query{m}.npz',im=np.stack(im),ok=np.stack(ok),valid=valid,P=P,pixels=d['pixels'])
    print(m,P.shape,valid.sum(),flush=True)
if __name__=='__main__':
    for v in map(int,sys.argv[1:]):build(v)
