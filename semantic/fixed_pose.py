"""Post-freeze simulation diagnostic. Reuse the first high-Sun solution at all lights."""
import sys
sys.path.insert(0,'../semantic')
import collect as c
import numpy as np
from multiprocessing import Pool

def run(m):
    assert m in (1,3,5,7)
    c.tr.setup(m)
    c.images=np.load(c.out/f'light{m}.npy',mmap_mode='r').reshape(-1,512,512)
    c.focals=np.full(len(c.images),c.tr.F)
    c.grids=np.tile([255.5,255.5,c.tr.F/6,-1],(len(c.images),1))
    c.kinds=['grid']*len(c.images)
    with Pool(6) as pool:rows=pool.map(c.photo,range(len(c.images)))
    c.feat=[(b,f) for a,b,f in rows]
    with np.load(c.out/f'scene{m}.npz') as original:
        c.P=np.tile(original['pose'][2],(4,1,1))
        # Compare only frames usable at the reference and current light.
        c.vis=np.minimum(original['vis'],original['vis'][2]).ravel()
        with Pool(6) as pool:S,counts=zip(*pool.map(c.station,range(12)))
        S=np.stack(S,1).reshape(4,144,12,2,4)
        np.testing.assert_allclose(S[2],original['feature'][2],atol=1e-6)
        np.savez_compressed(c.out/f'scene_fixed{m}.npz',feature=S[:,:,:,0])
    print('fixed pose',m,flush=True)
if __name__=='__main__':
    for m in (1,3,5,7):run(m)
