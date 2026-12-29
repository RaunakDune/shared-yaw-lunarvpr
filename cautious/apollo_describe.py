"""Cosines of the fresh Apollo sets with the old panoramas in the format of ../galatea2/film_describe.py.   GALATEA=repository NEWFILM=../fresh python apollo_describe.py OUT WEIGHTS      writes data/images_OUT.clean_fresh_documents.npz"""
import sys,os
from pathlib import Path
CD=Path(__file__).resolve().parent;G2=Path(os.environ.get('GALATEA2',CD.parent/'galatea2')).resolve();OUT,W=sys.argv[1:3];sys.path.insert(0,str(G2))
from describe import *
NF=Path(os.environ['NEWFILM']).resolve();RV=Path(os.environ.get('REVISIT',CD.parent/'revisit')).resolve();net=network(W);t=np.load(CD/'data/terrain_fresh_documents.npz');res={};V={}
def pictures(tag):
    if tag not in V:V[tag]=see(net,np.load(RV/f'data/film/{tag}.npy'))
    return V[tag]
q,w=see(net,np.load(NF/'data/film/doc.npy'))
for k in sorted({'_'.join(k.split('_')[:2]) for k in t.files if '_' in k}):
    i=t[k+'_query'];Y=t[k+'_old'];c=np.full((len(Y),len(i),Y.shape[1]),np.nan,'f4')
    for a,(g,r) in enumerate(zip(t[k+'_tags'],t[k+'_rows'])):r=r[r>=0];c[a,:,:len(r)]=(q[i]@pictures(str(g))[0][r].T).cpu().numpy()
    res.update({k+'_cosine':c,k+'_old':Y,k+'_weight':w[i].cpu().numpy(),k+'_own':t[k+'_own']})
np.savez_compressed(CD/f'data/images_{OUT}.clean_fresh_documents.npz',**res);print(OUT,len(res)//4,'sets')
