"""Use identical upper/lower image regions on the simulated sweeps."""
from multiprocessing import Pool
import texture as t
import strata as b
import numpy as np
from hashlib import sha256

if __name__=='__main__':
    for m in range(8):
        t.p.tr.setup(m)
        with Pool(8) as pool:b.images=np.concatenate(pool.map(t.query,range(12)))
        assert sha256(b.images.tobytes()).hexdigest()==str(np.load(f'texture{m}.npz')['pixels'])
        b.f=np.full(144,t.p.tr.F)
        with Pool(10) as pool:links=pool.map(b.sweep,np.arange(144).reshape(12,12))
        L=np.array([r for rows in links for r in rows]).reshape(-1,14)
        np.savez_compressed(f'strata{m}.npz',links=L)
        print(m,len(L),flush=True)
