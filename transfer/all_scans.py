"""Evaluate every available original scan without per-frame grid detection."""
import sys
sys.path.insert(0,'.')
from calibrate import extract,cv2,np,Path,Pool
from solver_api import run

def center(frame):
    raw=cv2.imread(str(Path.home()/'despina/data/apollo_raw'/(frame+'.png')),cv2.IMREAD_UNCHANGED)
    if raw.ndim==3:raw=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    if raw.dtype==np.uint16:raw=(raw/257).astype('uint8')
    h,w=raw.shape
    raw=cv2.GaussianBlur(raw,(9,9),1.6)
    step=54/512
    mat=np.array([[50.6,0,w/2],[0,50.6,h/2]])
    inv=mat@np.array([[step,0,-255.5*step],[0,step,-255.5*step],[0,0,1]])
    return extract(cv2.warpAffine(raw,inv,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP))

if __name__=='__main__':
    d=np.load('validation.npz')
    raw=d['raw']
    frames=d['frame'][raw]
    with Pool(4) as pool:edge=np.stack(pool.map(center,frames))
    T=np.load('maps.npz')['regional']
    scores=run(T,edge,512*60/54)[:,:,:,0].max(2)
    has=d['has'][raw]
    assert np.allclose(scores[has],np.load('controls.npz')['scan_center'])
    np.savez_compressed('all_scans.npz',frame=frames,truth=d['station'][raw],sites=d['sites'],
                        has=has,center=scores,center_vis=edge[:,:,1].mean(1),
                        nominal=d['nominal'][raw],nominal_vis=d['nominal_vis'][raw])
