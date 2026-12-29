"""Networks of the earlier studies, mixtures of their weights, and scores on the laboratory pictures and on simulated ground."""
import sys,os
from pathlib import Path
import numpy as np,torch,cv2
H=Path(__file__).resolve().parent;G2=Path(os.environ.get('GALATEA2',H.parent/'galatea2')).resolve();sys.path.insert(0,str(G2));import train as TR
from train import Net,dev
torch.set_grad_enabled(False)
FILES={'ft2':H.parent/'revisit/salad_ft2.pt','A':G2/'galatea2_224.pt','C':G2/'galatea2_322.pt'}
def state(name):
    d=torch.load(FILES.get(name,name),map_location='cpu');return d if any(k.startswith('net.') for k in d) else {'net.'+k:v for k,v in d.items()}
class Bank:
    """One network whose tuned tensors can be exchanged."""
    def __init__(s):s.net=Net().to(dev).eval();s.pub={k:v.clone() for k,v in s.net.tuned().items()}
    def put(s,d):
        x=dict(s.pub);x.update({k:v.to(dev) for k,v in d.items()});s.net.load_state_dict(x,strict=False);return s.net
    def mix(s,name,a,part='all'):
        """published + a (tuned - published), for all tensors, the backbone or the aggregation."""
        if name=='pub' or a==0:return s.put({})
        d=state(name);on=lambda k:part=='all' or (part=='agg')==k.startswith('net.agg');return s.put({k:(s.pub[k]+(a*(v.to(dev)-s.pub[k])) if on(k) else s.pub[k]) if not k.startswith('say') else v for k,v in d.items()})
def see(net,I,side):
    TR.SIDE=side;a=[net(TR.ready(torch.from_numpy(np.ascontiguousarray(I[i:i+48])).to(dev))) for i in range(0,len(I),48)];return torch.cat([x[0] for x in a]),torch.cat([x[1] for x in a])
T=[f'{i:02d}' for i in range(1,13)];SUN=('030','180','270','350');ROCKY=[0,1,2,3,4,6,7,8,9]
def lab(d='lab'):return {(t,p,s):np.stack([cv2.imread(str(H.parent/f'cautious/lab/{t}_{p}_{s}_{c}_{k}.jpg'),0) for c in 'LR' for k in range(3)]) for t in T for p in 'AC' for s in SUN}
def lab_describe(net,L,side):
    K=list(L);D,_=see(net,np.concatenate([L[k] for k in K]),side);n=np.cumsum([0]+[len(L[k]) for k in K]);return {k:D[a:b] for k,a,b in zip(K,n,n[1:])}
def lab_score(Ds,terr=range(12),pos=('AA','CC'),keep=False):
    """Share found and margin for every sandbox: (light, side). Ds: descriptors of one or more networks whose cosines are averaged."""
    out={}
    for name,P in (('light',[x for x in pos if x[0]==x[1]]),('side',[x for x in pos if x[0]!=x[1]] or (('AC','CA') if len(pos)==2 and len(terr)==12 else []))):
        h=np.zeros((len(list(terr)),0))
        for p,q in P:
            for a in SUN:
                for b in SUN:
                    if name=='light' and a==b:continue
                    r=[]
                    for i,j in enumerate(terr):
                        x=np.array([np.mean([(D[T[j],q,b]@D[T[k],p,a].T).amax(1).mean().item() for D in Ds]) for k in terr]);r.append(x.argmax()==i)
                    h=np.c_[h,r]
        out[name]=h
    return out
def places(DATA,blocks,limit=None):
    """Old and new photographs of simulated places."""
    DATA=Path(DATA);rd=lambda d,b,j:np.stack([cv2.imread(str(p),0) for p in sorted((DATA/d/'frames').glob(f'{b}_{j}_*.jpg'),key=lambda p:int(p.stem.split('_')[2]))]);return {b:[(rd('query',b,j),rd('map',b,j)) for j in range(len(np.load(DATA/f'query/sites{b}.npz')['sites']))][:limit] for b in blocks}
def sim_score(net,P,side,weights=False):
    """Right first choices from six photographs spread over the new visit."""
    h=[]
    for b,v in P.items():
        R=[see(net,r,side)[0] for _,r in v]
        for j,(q,_) in enumerate(v):Q,w=see(net,q,side);s=torch.stack([(Q@r.T).amax(1) for r in R]);n=len(Q);i=np.unique(np.rint(np.arange(6)*n/6).astype(int)) if n>6 else np.arange(n);h.append(int(((s*w)[:,i] if weights else s[:,i]).mean(1).argmax())==j)
    return np.array(h)
