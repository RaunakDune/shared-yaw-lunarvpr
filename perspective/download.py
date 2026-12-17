"""NASA PDS LOLA 128 samples per degree global cylindrical raster."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,hashlib
url='https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_128.img'
def get(lat):
    row=(90-lat)*128-160
    fn=Path(f'band{lat}.img')
    size=320*92160
    start=row*92160
    if not fn.exists() or fn.stat().st_size!=size:
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','300','--range',f'{start}-{start+size-1}',url,'-o',str(fn)],check=True)
    assert fn.stat().st_size==size
    print(hashlib.sha256(fn.read_bytes()).hexdigest(),fn,flush=True)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(get,[32,8,-35,86,-86]))
