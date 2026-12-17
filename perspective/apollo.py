"""Run after the simulation and freeze. This program never reads query labels."""
from pathlib import Path
import hashlib,numpy as np
from attitude import match

def check():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,p=line.split()
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p

def inputs(mission):
    if mission==15:
        T=np.load('../TerrainPose/maps.npz')['merged'][:,:,0]
        E=np.load('../TerrainPose/observations.npz')['edge']
        mask=np.zeros(len(E),bool)
    else:
        T=np.load(f'../apollo{mission}/maps.npz')['regional'][:,:,0]
        d=np.load(f'../apollo{mission}/validation.npz')
        E=d['nominal_edge'].astype(float)
        mask=d['has']
        E[mask]=d['film_edge']
    return T,E,np.where(mask,512*60/54,256/np.tan(np.deg2rad(24.5)))

if __name__=='__main__':
    check()
    for mission in [15,16,17]:
        T,E,F=inputs(mission)
        scores,rot=map(np.stack,zip(*(match(T,e,f) for e,f in zip(E,F))))
        assert np.isfinite(scores).all() and np.allclose(np.linalg.det(rot),1)
        np.savez_compressed(f'photo{mission}.npz',scores=scores,rot=rot)
        print(mission,len(E),flush=True)
