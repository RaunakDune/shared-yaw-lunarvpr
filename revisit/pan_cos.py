"""Cosines between all pairs of old Apollo panoramas of one mission, for pans.py.   GALATEA=repository TUNED=salad_ft2.pt python pan_cos.py"""
import sys,os
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,os.environ['GALATEA']+'/src');import nets
net=nets.DinoSalad().cuda();torch.set_grad_enabled(False);x=net.load_state_dict(torch.load(os.environ['TUNED']),strict=False);assert not x.unexpected_keys;D=HERE/'data/film';f=lambda I:torch.cat([net(nets.to_rgb_tensor(list(I[i:i+32]),(224,224)).cuda()) for i in range(0,len(I),32)]).float();K=[p.stem for p in sorted(D.glob('*.npy')) if p.stem!='doc'];V={k:f(np.load(D/f'{k}.npy')) for k in K};np.savez_compressed(D/'pan_cosine.npz',**{f'{a}|{b}':(V[a]@V[b].T).cpu().numpy() for a in K for b in K if a!=b});print(len(K))
