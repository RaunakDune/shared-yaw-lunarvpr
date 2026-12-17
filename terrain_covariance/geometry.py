"""Map-only diagnostic at 1.5 degrees, roughly one sample near image centre."""
import numpy as np
from pathlib import Path
from metrics import train,test

def describe(name,h,r):
    r=r.astype(float)
    a=np.deg2rad(np.arange(3600)*.1)
    xyz=np.stack([r*np.sin(a),r*np.cos(a),r*np.tan(np.deg2rad(h))],-1)
    d=np.linalg.norm(xyz-np.roll(xyz,15,axis=-2),axis=-1)
    sd=np.rad2deg(2*np.cos(np.deg2rad(h))**2/r)
    print(name,'median range, separation, kernel, fraction capped',
          np.round([np.median(r),np.median(d),np.median(np.exp(-.5*(d/250)**2)),(sd>=.25).mean()],4))
for m in (15,16,17):
    path=Path('../TerrainPose' if m==15 else f'../apollo{m}')
    h=np.load(path/'maps.npz')['merged' if m==15 else 'regional'][:,:,0]
    r=np.load(f'range{m}.npz')['distance'][:,0]
    describe(m,h,r)
for name in train+test:
    describe(name,np.load('../perspective/'+name+'.npz')['terrain'],np.load('sim_range.npz')[name][:,0])
