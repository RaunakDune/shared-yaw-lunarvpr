"""Cosines on Apollo film in the format of describe.py.   GALATEA=repository python film_describe.py OUT WEIGHTS      reads data/terrain_film_*.npz, writes data/images_OUT_film_*.npz
Photographs without their reseau marks, from ../revisit/data/film."""
import sys,os
from pathlib import Path
from describe import *
OUT,W=sys.argv[1:3];F_=Path(os.environ.get('REVISIT',HERE.parent/'revisit'))/'data/film';net=network(W);V={p.stem:see(net,np.load(p)) for p in sorted(F_.glob('*.npy'))}
for mode in ('documents','panorama'):
    t=np.load(HERE/f'data/terrain_film_{mode}.npz');res={}
    for k in sorted({'_'.join(k.split('_')[:2]) for k in t.files if '_' in k}):
        q,w=V['doc' if mode=='documents' else str(t[k+'_tag'])];i=t[k+'_query'];Y=t[k+'_old'];c=np.full((len(Y),len(i),Y.shape[1]),np.nan,'f4')
        for a,(g,r) in enumerate(zip(t[k+'_tags'],t[k+'_rows'])):r=r[r>=0];c[a,:,:len(r)]=(q[i]@V[str(g)][0][r].T).cpu().numpy()
        res.update({k+'_cosine':c,k+'_old':Y,k+'_weight':w[i].cpu().numpy(),k+'_own':t[k+'_own']})
    np.savez_compressed(HERE/f'data/images_{OUT}_film_{mode}.npz',**res);print(OUT,mode,len(res)//4,'cases')
