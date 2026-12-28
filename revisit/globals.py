"""Whole image descriptors: DINOv2 with SALAD as published (Izquierdo and Civera, 2024), or as tuned by globals_ft.py if TUNED names its file.   GALATEA=repository [TUNED=salad_ft.pt] python globals.py OUT DATA BLOCK...
Score of a place: mean over the new photographs of the largest cosine to any old photograph taken there. Writes data/globals_OUT.npz, and in data/pairs_OUT.npz the cosine of every new with every old photograph and the azimuths of the old ones."""
import sys,os
from pathlib import Path
import numpy as np,torch,cv2
HERE=Path(__file__).resolve().parent;OUT,DATA,bl=sys.argv[1],Path(sys.argv[2]),sys.argv[3:];sys.path.insert(0,os.environ['GALATEA']+'/src');import nets
net=nets.DinoSalad().cuda();torch.set_grad_enabled(False);TU=os.environ.get('TUNED');SIDE=224 if TU else 322
if TU:x=net.load_state_dict(torch.load(TU),strict=False);assert not x.unexpected_keys
f=lambda I:torch.cat([net(nets.to_rgb_tensor(I[i:i+32],(SIDE,SIDE)).cuda()) for i in range(0,len(I),32)]).float();rows=[];pairs=[]
def pick(n,which):k={'all':n,'six':6,'three':3,'one':1}[which];return np.arange(n) if k>=n else np.unique(np.rint(np.arange(k)*n/k).astype(int))
rd=lambda d,b,j:[cv2.imread(str(p),0) for p in sorted((DATA/d/'frames').glob(f'{b}_{j}_*.jpg'),key=lambda p:int(p.stem.split('_')[2]))]
for b in bl:
    n=len(np.load(DATA/f'query/sites{b}.npz')['sites']);R=[f(rd('map',b,j)) for j in range(n)];YR=np.full((n,24),np.nan,'f4')
    for j in range(n):y=np.load(DATA/f'map/ref{b}_{j}.npz')['yaw'];YR[j,:len(y)]=y
    for j in range(n):
        Q=f(rd('query',b,j));r=np.load(DATA/f'map/ref{b}_{j}.npz');S=torch.stack([(Q@a.T).amax(1) for a in R],1);c=np.full((n,24,24),np.nan,'f4')
        for k,a in enumerate(R):c[k,:len(Q),:len(a)]=(Q@a.T).cpu().numpy()
        pairs.append((int(b),j,len(Q),c,YR))
        for w in ('one','three','six','all'):rows.append((int(b),j,w,float(np.hypot(*r['off'])),str(r['kind']),S[pick(len(Q),w)].mean(0).cpu().numpy()))
np.savez_compressed(HERE/f'data/pairs_{OUT}.npz',**{k:np.array([p[i] for p in pairs]) for i,k in enumerate(('block','site','photographs','cosine','yaw'))})
np.savez_compressed(HERE/f'data/globals_{OUT}.npz',**{k:np.array([r[i] for r in rows]) for i,k in enumerate(('block','site','views','distance','kind','score'))})
for w in ('one','three','six','all'):x=[r for r in rows if r[2]==w];print(w,'%d/%d'%(sum(int(r[5].argmax()==r[1]) for r in x),len(x)),' within 10 m %d/%d'%(sum(int(r[5].argmax()==r[1]) for r in x if r[3]<10),sum(r[3]<10 for r in x)))
