"""Extract compact native-resolution DTM windows from the LROC PDS archive."""
import requests,concurrent.futures as cf,sys,re,hashlib
from pathlib import Path
import numpy as np,rasterio
from rasterio.windows import Window
from pyproj import Transformer
url='https://data.lroc.im-ldi.com/lroc/view_rdr_product/NAC_DTM_'
def get(site):
    try:
        page=requests.get(url+site,timeout=35).text
        link=re.search(r'href="(https://[^"]+/NAC_DTM_'+site+r'\.TIF)"',page)[1]
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT=40):
            with rasterio.open('/vsicurl/'+link) as d:
                step=float(d.res[0])
                n=int(1550/step)
                print(site,d.shape,step,flush=True)
                if not 1<=step<=5:return
                for a in [.5,.4,.6,.3,.7]:
                    for b in [.5,.45,.55]:
                        i,j=round(d.height*a),round(d.width*b)
                        if min(i,j,d.height-i,d.width-j)<n+1:continue
                        z=d.read(1,window=Window(j-n,i-n,2*n+1,2*n+1),masked=True).filled(np.nan)
                        if not np.isfinite(z).all() or abs(z).max()>15000:continue
                        crs=d.crs.to_wkt()
                        import pyproj
                        ll=Transformer.from_crs(crs,pyproj.CRS(crs).geodetic_crs,always_xy=True).transform(*d.xy(i,j))
                        np.savez_compressed(site+'.npz',z=z,step=step,lonlat=ll,row=i,col=j,link=link,crs=crs)
                        print('OK',site,ll,z.std(),flush=True)
                        return
        print('no window',site)
    except Exception as e:print(site,str(e)[:200],flush=True)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(get,sys.argv[1:]))
