"""Joins the files of terrain_g2.py that were computed in parts.   python join.py OUT PART..."""
import sys
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent/'data';r={}
for p in sys.argv[2:]:z=np.load(D/f'terrain_{p}.npz');r.update({k:z[k] for k in z.files})
np.savez_compressed(D/f'terrain_{sys.argv[1]}.npz',**r);print(sys.argv[1],len(r))
