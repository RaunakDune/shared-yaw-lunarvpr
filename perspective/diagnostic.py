"""Post-evaluation fitted roll diagnostic. No label-dependent re-ranking."""
from attitude import predict
import numpy as np
for m in (15,16,17):
    d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
    a=np.load(f'photo{m}.npz')
    p=predict(a['scores'])
    R=a['rot'][np.arange(len(p)),p]
    roll=np.abs(np.rad2deg(np.arctan2(R[:,1,0],R[:,1,1])))
    hit=sites[p]==d['station']
    for correct in (True,False):
        mask=(p!=-1)&(hit==correct)
        print(m,'correct',correct,'n',mask.sum(),'median absolute roll',np.median(roll[mask]))
