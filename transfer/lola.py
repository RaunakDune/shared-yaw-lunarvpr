"""LOLA-only retrieval map on the generator's metric coordinates."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scipy.ndimage import map_coordinates
import subprocess,numpy as np
url='https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_256_00n_90n_000_180.img'
def strip(row):
    fn=Path(f'lola{row}.img')
    size=64*92160
    start=row*92160
    if not fn.exists() or fn.stat().st_size!=size:
        subprocess.run(['curl','--retry','3','--max-time','200','-fsSL','--range',f'{start}-{start+size-1}',url,'-o',str(fn)],check=True)
    assert fn.stat().st_size==size
    return np.memmap(fn,mode='r',dtype='<i2',shape=(64,46080))[:,16384:16896].copy()
with ThreadPoolExecutor(6) as pool:
    z=np.concatenate(list(pool.map(strip,range(19776,20160,64))))*.5
y,x=np.mgrid[-750:751,-930:931]
h=map_coordinates(z,[191.5+y*30*256/30323.35,255.5+x*30*256/(30323.35*np.cos(np.deg2rad(12)))],order=1)
orig=np.load('local.npy')
print('Map correlation and median absolute difference (m)',np.corrcoef(orig.ravel(),h.ravel())[0,1],np.median(abs(orig-h)))
np.save('lola.npy',h)
