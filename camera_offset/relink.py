"""Offset-aware links for archived correspondences. python relink.py DIR BLOCK...  writes links{m}_{j}_{l}.npz beside match{m}_{j}_{l}.npz"""
from offset import *
from multiprocessing import Pool
import os
def go(f):
    d=np.load(f.parent/f.name.replace('match','obs'));q=np.load(f);o={}
    for k in (0,1):
        N,s=links(24,d[f'L{k}'],q[f'M{k}']);o.update({f'N{k}':N,f'g{k}':s['g'],f'sd{k}':s['sd'],f'rel{k}':s['rel'],f'R{k}':s['R'],f'e{k}':s['e'],f'group{k}':s['group']})
    np.savez_compressed(f.parent/f.name.replace('match','links'),**o)
if __name__=='__main__':
    D=Path(sys.argv[1]).resolve();F=[f for m in sys.argv[2:] for f in sorted(D.glob(f'match{m}_*.npz'))]
    with Pool(int(os.environ.get('P','30'))) as p:p.map(go,F,chunksize=1)
    print(len(F),'sweeps relinked')
