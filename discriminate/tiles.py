"""Export only map-side terrain. Run from discriminate/."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path('../geograph').resolve()))
from data import M,np
Path('work').mkdir(exist_ok=True)
for m in map(int,sys.argv[1:]):
    step=5 if m==17 or (m<8 and m//2%2) else 2
    z=M.g.synthetic(m,step)[0] if m<8 else np.load('../multibase/nac_tiles.npz')[str(m)]
    r=int(210/step)
    c=len(z[0])//2
    z=z[:,c-r:c+r+1,c-r:c+r+1]
    assert np.isfinite(z).all()
    np.savez_compressed(f'work/local{m}.npz',z=z.astype('f'),step=step)
