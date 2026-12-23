"""Handle missing peripheral NAC cells outside the supported rendering radius."""
from pathlib import Path
import numpy as np
Path('work').mkdir(exist_ok=True)
for m in [15,16,17]:
    step=5 if m==17 else 2
    z=np.load('../multibase/nac_tiles.npz')[str(m)]
    r=int(210/step)
    c=len(z[0])//2
    z=z[:,c-r:c+r+1,c-r:c+r+1].copy()
    i,y,x=np.where(~np.isfinite(z))
    if len(i):
        radius=step*np.hypot(y-r,x-r)
        print(m,'missing',len(i),'nearest m',min(radius))
        assert min(radius)>60+95+48+step*2
        assert np.all(abs(x-r)==r)
        z[i,y,x]=z[i,y,x-np.sign(x-r)]
    assert np.isfinite(z).all()
    np.savez_compressed(f'work/local{m}.npz',z=z.astype('f'),step=step)
