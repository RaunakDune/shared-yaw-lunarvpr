"""Cosines between every new photograph of ../new_film and every photograph of the old panoramas.   GALATEA=repository TUNED=salad_ft2.pt NEWFILM=... python film_cos.py      reads data/film/*.npy from clean_film.py, writes data/film/cosine.npz"""
import sys,os
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,os.environ['GALATEA']+'/src');import nets
net=nets.DinoSalad().cuda();torch.set_grad_enabled(False);TU=os.environ.get('TUNED');SIDE=224 if TU else 322
if TU:x=net.load_state_dict(torch.load(TU),strict=False);assert not x.unexpected_keys
f=lambda I:torch.cat([net(nets.to_rgb_tensor(list(I[i:i+32]),(SIDE,SIDE)).cuda()) for i in range(0,len(I),32)]).float();D=HERE/'data/film';Q=f(np.load(D/'doc.npy'));o={}
for p in sorted(D.glob('*.npy')):
    if p.stem!='doc':o[p.stem]=(Q@f(np.load(p)).T).cpu().numpy()
np.savez_compressed(D/('cosine.npz' if TU else 'cosine_published.npz'),**o);print(len(o),'panoramas',Q.shape)
