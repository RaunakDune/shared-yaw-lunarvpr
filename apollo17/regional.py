"""Read only the relevant latitude strip of the PDS float tile."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess, numpy as np,hashlib
url='https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/sldem2015/tiles/float_img/sldem2015_512_00n_30n_000_045_float.img'
def download(row):
    size=128*92160
    start=row*92160
    fn=Path(f'part{row}.img')
    if not fn.exists() or fn.stat().st_size!=size:
        subprocess.run(['curl','--retry','3','--max-time','200','-fsSL','--range',f'{start}-{start+size-1}',url,'-o',str(fn)],check=True)
    assert fn.stat().st_size==size
    print(row,hashlib.sha256(fn.read_bytes()).hexdigest(),flush=True)
    return np.memmap(fn,mode='r',dtype='<f4',shape=(128,23040))[:,14592:16896].copy()
with ThreadPoolExecutor(6) as pool:
    terrain=np.concatenate(list(pool.map(download,range(4096,6016,128))))
assert terrain.shape==(1920,2304) and np.max(abs(terrain))<15
np.save('sldem.npy',terrain*1000)



