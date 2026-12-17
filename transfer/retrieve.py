"""Run the unchanged Apollo solver on independently sampled map horizons."""
import sys,json
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import map_coordinates, gaussian_filter
sys.path.insert(0,'../apollo16')
from calibrate import extract
from solver_api import run

from profiles import horizon

poses=json.load(open('poses.json'))
coords=np.array([[p['east'],p['north']] for p in poses])
assert len(coords)==12
t=np.random.default_rng(1701).uniform(0,2*np.pi,12)
grid=np.load('local.npy')
if '--maps' in sys.argv:
    grids={'same':(grid,coords),'offset':(grid,coords+100*np.stack((np.cos(t),np.sin(t)),1)),
           'smooth':(gaussian_filter(grid,4),coords)}
    if Path('lola.npy').exists():grids['lola']=(np.load('lola.npy'),coords)
    for name,(z,xy) in grids.items():
        profile=np.stack([horizon(z,x,y) for x,y in xy])
        assert np.isfinite(profile).all()
        np.save('profiles_'+name+'.npy',profile)
        print(name,flush=True)
    sys.exit()

edges=[]
for k in range(2):
    for j in range(12):
        stem=f'v{k}_{j:02d}'
        a=np.load(stem+'.npz')
        y=a['edge'][16:496]
        valid=np.isfinite(y)&(y>=5)&(y<=506)
        ideal=np.stack([np.where(valid,y,256),valid],1).reshape(96,5,2).mean(1)
        assert a['shade'].shape==(512,512)
        edges.append([extract(cv2.imread(stem+'.png',0)),extract(a['shade']),ideal])
edges=np.array(edges).transpose(1,0,2,3)
out=dict(edges=edges,truth=np.tile(np.arange(12),2),heading=np.tile([p['heading'] for p in poses],2))
for path in sorted(Path('.').glob('profiles_*.npy')):
    key=path.stem.split('_')[1]
    T=np.load(path)
    out['map_'+key]=T
    a=run(T[:,:,None],edges.reshape(-1,96,2),256/np.tan(np.deg2rad(24.5)))
    a=a.reshape(3,24,12,720,5)
    out[key]=a[...,0].max(-1)
    out[key+'_yaw']=a[...,0].argmax(-1)*.5
    out[key+'_fixed']=a[...,4].max(-1)
    print(key,flush=True)
np.savez_compressed('synthetic.npz',**out)
