"""Cosines between new and old photographs and the weights of the new ones.   GALATEA=repository python describe.py OUT WEIGHTS DATA BLOCK...      writes data/images_OUT.npz
WEIGHTS: a file of train.py or of ../revisit/globals_ft.py, or - for SALAD as published at 322 pixels. SIDE as in training."""
import sys,os
from pathlib import Path
if sys.argv[2]=='-':os.environ['SIDE']='322'
from train import *
torch.set_grad_enabled(False)
def network(w):
    net=Net().to(dev).eval();return net if w=='-' else net.take(w)
def see(net,I):a=[net(ready(torch.from_numpy(np.ascontiguousarray(I[i:i+48])).to(dev))) for i in range(0,len(I),48)];return torch.cat([x[0] for x in a]),torch.cat([x[1] for x in a])
if __name__=='__main__':
    OUT,W,DATA,bl=sys.argv[1],sys.argv[2],Path(sys.argv[3]),sys.argv[4:];net=network(W);res={};hit=[]
    rd=lambda d,b,j:np.stack([cv2.imread(str(p),0) for p in sorted((DATA/d/'frames').glob(f'{b}_{j}_*.jpg'),key=lambda p:int(p.stem.split('_')[2]))])
    for b in bl:
        n=len(np.load(DATA/f'query/sites{b}.npz')['sites']);R=[see(net,rd('map',b,j))[0] for j in range(n)];Y=np.full((n,24),np.nan,'f4')
        for j in range(n):y=np.load(DATA/f'map/ref{b}_{j}.npz')['yaw'];Y[j,:len(y)]=y
        for j in range(n):
            Q,w=see(net,rd('query',b,j));c=np.full((n,len(Q),24),np.nan,'f4')
            for k,a in enumerate(R):c[k,:,:len(a)]=(Q@a.T).cpu().numpy()
            res.update({f'{b}_{j}_cosine':c,f'{b}_{j}_old':Y,f'{b}_{j}_weight':w.cpu().numpy()});s=np.nanmax(np.nan_to_num(c,nan=-9),2);i=np.unique(np.rint(np.arange(6)*len(Q)/6).astype(int)) if len(Q)>6 else np.arange(len(Q));w=w.cpu().numpy();hit.append((s[:,i].mean(1).argmax()==j,(s[:,i]*w[i]).mean(1).argmax()==j,(s*w).mean(1).argmax()==j))
    np.savez_compressed(HERE/f'data/images_{OUT}.npz',**res);h=np.array(hit);print(OUT,len(h),'places: six photographs %d, with weights %d, all with weights %d'%tuple(h.sum(0)),flush=True)
