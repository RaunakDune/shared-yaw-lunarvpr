"""Output of the network of ../sun_heading for stored photographs. Run there.  python ../south_pole/oldnet.py OUTDIR PREFIX IN.npz..."""
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path.cwd()));import sunnet as s
N=s.load()
for a in sys.argv[3:]:np.savez(Path(sys.argv[1])/f'{sys.argv[2]}{Path(a).stem}.npz',logp=s.predict(N,np.load(a)['image']).cpu().numpy())
