"""Terrain tables of the test ground to one place.   python join.py"""
import shutil,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent;z={}
for p in ('t1','t2'):t=np.load(H/f'test/data/terrain_{p}_documents.npz');z.update({k:t[k] for k in t.files})
np.savez_compressed(H/'data/terrain_turned_documents.npz',**z);print(sum(k.endswith('photographs') for k in z),'places')
for n in ('turned_panorama','natural_documents','natural_panorama'):shutil.copy(H/f'test/data/terrain_{n}.npz',H/'data')
