"""Run from dense/ on the original Linux renderer host."""
import sys,hashlib
sys.path.insert(0,'.')
from multiprocessing import Pool
import numpy as np
import pan_sim,terrain as tr
from pathlib import Path

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        assert 0<=m<8
        tr.setup(m)
        with Pool(6) as pool:
            x=np.concatenate([row[0] for row in pool.map(pan_sim.query,range(12))])
        digest=hashlib.sha256(x.tobytes()).hexdigest()
        assert digest==str(np.load(f'pset{m}.npz')['pixels'])
        np.save(f'../appearance/frames{m}.npy',x)
        print('verified',m,digest,flush=True)
