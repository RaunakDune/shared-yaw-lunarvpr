"""Unseen longitude blocks with the physical renderer only. Reuse regional.py strips."""
import numpy as np,sys
from pathlib import Path
from scipy.ndimage import map_coordinates
from profiles import horizon
from solver_api import run
sys.path[:0]=['../apollo16',str(Path.home()/'despina')]
from despina.dem import DEM
from despina.raycast import Camera,RenderConfig,render_view
from calibrate import extract
rng=np.random.default_rng(17122027)
y,x=np.mgrid[-750:751,-930:931]
strip=np.concatenate([np.memmap(f'part{row}.img',mode='r',dtype='<f4',shape=(128,23040)) for row in range(8832,9600,128)])
out={}
for lon in [50,57,73,84]:
    grid=map_coordinates(strip,[383.5+y*30*512/30323.35,(lon-45)*512-.5+x*30*512/(30323.35*np.cos(np.deg2rad(12)))],order=1)*1000
    dem=DEM(grid,30.)
    coords=[]
    while len(coords)<12:
        u,v=rng.uniform([-14000,-7000],[14000,7000])
        if all(np.hypot(u-a,v-b)>3000 for a,b in coords):coords.append((u,v))
    pose=np.c_[coords,rng.uniform(0,360,12),rng.uniform(-14,-5,12)]
    edges=[]
    for sun in (110.,290.):
        for u,v,hd,pitch in pose:
            cam=Camera(row=750-v/30,col=930+u/30,heading_deg=hd,pitch_deg=pitch,width=512,height=512)
            sim=render_view(dem,cam,RenderConfig(sun_az_deg=sun,sun_el_deg=20,max_range_m=12500),device='cuda:0')
            edges.append(extract(sim.sim_image))
    T=np.stack([horizon(grid,u,v) for u,v in coords])
    edges=np.stack(edges)
    a=run(T[:,:,None],edges,256/np.tan(np.deg2rad(24.5)))
    out.update({str(lon)+k:b for k,b in dict(pose=pose,edges=edges,terrain=T,joint=a[...,0].max(2)).items()})
    print(lon,flush=True)
np.savez_compressed('regions.npz',**out)
