"""Shared plumbing: sweeps with rotation-only or offset-aware links for the trajectory filter of ../uncertain_motion.
KINDS: rot  one rotation per image pair, as in every earlier study.   off  rotations estimated together with the camera offset."""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;UM=ROOT/'uncertain_motion';DATA=HERE/'data';CACHE=Path(os.environ.get('CACHE',HERE/'cache'))
sys.path[:0]=[str(UM)]
import model,controls
from model import *
from controls import study,soft,rigid,OLD,RIGID,SCALES
HERE=Path(__file__).resolve().parent;DATA=HERE/'data';CACHE=Path(os.environ.get('CACHE',HERE/'cache'))
KINDS=('rot','off')
TRAIN=list(range(301,309));CAL=list(range(321,329))
def use(kind,**kw):
    """Select the link-error model that belongs to a kind of link."""
    model.LINK.clear();model.LINK.update(json.loads((HERE/f'link_{kind}.json').read_text()));model.LINK.update(kw)
def encode(N,kappa):
    """Offset-aware links in the columns the filter reads. The predicted SD takes the place of the match count and the offset that of the residual."""
    if not len(N):return np.zeros((0,13))
    L=N[:,:13].copy();L[:,2]=20*(.05/np.maximum(N[:,13],.005))**2;L[:,3]=.01*max(float(kappa),.02);return L
def simulated(m,arm,kind,root=DATA):
    root=Path(root);bank=np.load(root/f'bank{m}.npz')['bank'];pose=np.load(root/f'pose{m}.npz');S=pose['P'].shape[1];rows=[]
    for j in range(8):
        for l in range(S):
            d=np.load(root/f'obs{m}_{j}_{l}.npz');q=np.load(root/f'links{m}_{j}_{l}.npz');E=d['edge'][arm];raw=d[f'L{arm}'] if kind=='rot' else q[f'N{arm}'][:,:13]
            rows.append(dict(block=m,arm=arm,group=j*S+l,station=j,sun=round(float(d['sun'][1]),3),keys=np.arange(0,24,4),C=d['C'],G=np.tile(np.eye(3),(24,1,1)),raw=raw,
                L=raw if kind=='rot' else encode(q[f'N{arm}'],q[f'g{arm}'][0]),edge=E,f=np.full(6,FOCAL),V=E[:,:,1].mean(1)>=.1,P=pose['P'][j,l,arm]))
    return bank,rows
def plain(r):return dict(r,L=r['raw'])       # what the earlier solvers read: match counts and residuals
