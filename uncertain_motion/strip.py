"""Fetch 320 lines of LOLA LDEM_128 centered on a latitude. python strip.py LATITUDE DIRECTORY"""
import subprocess,hashlib,sys
from pathlib import Path
lat=int(sys.argv[1]);out=Path(sys.argv[2])/f'band{lat}.img'
url='https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_128.img'
start=((90-lat)*128-160)*92160;size=320*92160
subprocess.run(['curl','-fsSL','--range',f'{start}-{start+size-1}',url,'-o',str(out)],check=True)
assert out.stat().st_size==size;print(hashlib.sha256(out.read_bytes()).hexdigest(),out.name)
