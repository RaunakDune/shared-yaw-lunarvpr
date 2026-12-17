"""Blind synthetic test, one image per site per Sun direction."""
import sys,json,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from scipy.ndimage import map_coordinates
root=Path.home()/'despina'
sys.path.insert(0,str(root))
from despina.dem import DEM
from despina.raycast import Camera,RenderConfig,render_view
from despina import constraints as C
from despina.pipeline import Despina,GenConfig
assert torch.cuda.device_count()==2
W=root/'runs/main'
rng=np.random.default_rng(17122026)
coords=[]
while len(coords)<12:
    x,y=rng.uniform([-14000,-7000],[14000,7000])
    if all(np.hypot(x-a,y-b)>3000 for a,b in coords):coords.append((x,y))
poses=[]
for j,(x,y) in enumerate(coords):
    hd=rng.uniform(0,360)
    poses.append(dict(site=j,east=x,north=y,lon=65+x/(30323.35*np.cos(np.deg2rad(12))),lat=12+y/30323.35,heading=hd,pitch=rng.uniform(-14,-5)))
Path('poses.json').write_text(json.dumps(poses,indent=2))
from diffusers import StableDiffusionXLControlNetPipeline as Pipe
original=Pipe.load_lora_weights
def explicit(self,*args,**kwargs):
    kwargs['weight_name']='pytorch_lora_weights.safetensors'
    return original(self,*args,**kwargs)
Pipe.load_lora_weights=explicit
print('loading',flush=True)
model=Despina('cuda:0,cuda:1',lora_path=str(W/'lora_noff'),controlnet_paths={'depth':str(W/'cn_depth'),'softedge':str(W/'cn_softedge')})
cfg=GenConfig(name='full',steps=14,size=512)
for _ in range(300):
    if Path('sldem.npy').exists():break
    time.sleep(2)
z=np.load('sldem.npy')
# Local metric grid, 30 m spacing with the regional raster interpolated at pixel centers.
y,x=np.mgrid[-750:751,-930:931]
h=map_coordinates(z,[383.5+y*30*512/30323.35,511.5+x*30*512/(30323.35*np.cos(np.deg2rad(12)))],order=1)
np.save('local.npy',h)
dem=DEM(h,30.)
for k,sun in enumerate([110.,290.]):
    for p in poses:
        j=p['site']; stem=f'v{k}_{j:02d}'
        if Path(stem+'.png').exists():continue
        start=time.time()
        cam=Camera(row=750-p['north']/30,col=930+p['east']/30,heading_deg=p['heading'],pitch_deg=p['pitch'],width=512,height=512)
        sim=render_view(dem,cam,RenderConfig(sun_az_deg=sun,sun_el_deg=20,max_range_m=12500),device='cuda:1')
        soft=C.soft_edges(sim.sim_image,'cuda:0')
        np.savez_compressed(stem+'.npz',shade=sim.sim_image,edge=sim.skyline,depth=sim.inv_depth,soft=soft)
        cond={'depth':Image.fromarray(sim.inv_depth),'softedge':Image.fromarray(soft)}
        img=model.generate(C.dem_prompt('hilly'),cond,cfg,seed=65100+j+100*k)
        img.save(stem+'.png')
        print(stem,time.time()-start,flush=True)
