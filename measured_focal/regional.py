"""SLDEM2015 strips (512 pixels per degree) for the Apollo 11, 12 and 14 regions. python regional.py DIR"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,numpy as np,hashlib,sys
URL='https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/sldem2015/tiles/float_img/sldem2015_512_%s_float.img'
# tile, first row, last row, first column, last column.  Rows count from the northern edge of the tile.
PARTS={11:[('00n_30n_000_045',14080,15360,9984,14080),('30s_00s_000_045',0,640,9984,14080)],
       12:[('30s_00s_315_360',640,2816,10112,15104)],14:[('30s_00s_315_360',640,2816,10112,15104)]}
TOP={11:(30.,14080,9984,0.),12:(0.,640,10112,315.),14:(0.,640,10112,315.)}   # latitude of row zero, first row, first column, longitude of column zero
def chunk(a):
    tile,row,out=a;size=128*92160;fn=out/f'{tile}_{row}.img'
    if not fn.exists() or fn.stat().st_size!=size:subprocess.run(['curl','--retry','5','--max-time','900','-fsSL','--range',f'{row*92160}-{row*92160+size-1}',URL%tile,'-o',str(fn)],check=True)
    assert fn.stat().st_size==size;return fn
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    for m in (11,12):
        z=[]
        for tile,a,b,c,d in PARTS[m]:
            with ThreadPoolExecutor(6) as p:F=list(p.map(chunk,[(tile,r,out) for r in range(a,b,128)]))
            z.append(np.concatenate([np.fromfile(f,'<f4').reshape(128,23040)[:,c:d] for f in F]))
        z=np.concatenate(z);assert abs(z).max()<15;np.save(out/f'sldem{m}.npy',z*1000);print(m,z.shape,hashlib.sha256(z.tobytes()).hexdigest(),flush=True)
    (out/'sldem14.npy').unlink(missing_ok=True);(out/'sldem14.npy').symlink_to('sldem12.npy')
