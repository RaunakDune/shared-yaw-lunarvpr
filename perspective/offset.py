"""Perturb all reference positions. Keep query masks and solver unchanged."""
import numpy as np
from simulate import blocks,shift,profile,F,Pool
from attitude import match
import sys
sys.path.insert(0,'../transfer')
from solver_api import run

def shifted(args):
    mid,lat,lon,az=args
    z=np.memmap(f'band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
    return profile(z,mid,*shift(lat,lon,az,150.),3600,75)

if __name__=='__main__':
    rng=np.random.default_rng(17122029)
    out={}
    with Pool(2) as pool:
        for name,mid,_ in blocks:
            d=np.load(name+'.npz')
            E=d['edge']
            T=np.stack(pool.map(shifted,[(mid,a,b,rng.uniform(0,2*np.pi)) for a,b in d['position']]))
            out[name+'_map']=T
            out[name+'_prior']=run(T[:,:,None],E,F)[...,0].max(-1)
            out[name+'_new']=np.stack([match(T,e,F)[0] for e in E])
            print(name,flush=True)
    np.savez_compressed('offsets.npz',**out)
