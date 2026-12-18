"""From dense/ on Joshi. Read LROC NAC map windows and resample to local east/north."""
import hashlib
from pathlib import Path
import rasterio
from rasterio.windows import Window
import terrain as tr
from scipy.ndimage import map_coordinates
import numpy as np

def centers(src,m):
    w=src.crs.to_dict()
    print(m,w,src.res,src.shape)
    for lat,lon,*_ in tr.positions:
        X=tr.R*np.deg2rad(lon-w['lon_0'])*np.cos(np.deg2rad(w['lat_ts']))
        Z=tr.R*np.deg2rad(lat)
        yield (~src.transform)*(X,Z)

if __name__=='__main__':
    out={}
    for m in [17,16,15]:
        tr.setup(m)
        path=Path.home()/f'apollo_bench/dtm/NAC_DTM_APOLLO{m}.TIF'
        print(path,hashlib.sha256(path.read_bytes()).hexdigest())
        with rasterio.open(path) as src:
            step=round(src.res[0])
            assert step==(5 if m==17 else 2)
            tiles=[]
            for i,(x,y) in enumerate(centers(src,m)):
                v=round(300/step)
                l,t=int(x)-v,int(y)-v
                patch=src.read(1,window=Window(l,t,2*v+1,2*v+1),masked=True).filled(np.nan)
                u=np.arange(-250//step,250//step+1)
                ratio=np.cos(np.deg2rad(src.crs.to_dict()['lat_ts']))/np.cos(np.deg2rad(tr.positions[i][0]))
                grid=map_coordinates(patch,np.broadcast_arrays(y-.5-t+u[:,None],x-.5-l+u*ratio),order=1)
                print(m,i,np.isfinite(grid).mean(),np.nanmin(grid),np.nanmax(grid))
                tiles.append(grid)
            out[str(m)]=np.stack(tiles)
    np.savez_compressed('nac_tiles.npz',**out)
