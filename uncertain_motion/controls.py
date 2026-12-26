"""Matched controls on identical inputs: the previous soft solver, the rigid shared trajectory and its independent integral."""
from model import *
from contextlib import chdir
with chdir(REPO/'persistent'):
    import study
    OLD=json.loads(Path('config.json').read_text())
RIGID=json.loads((REPO/'trajectory/config.json').read_text())
SCALES=[.125,.25,.5,1,2]
_R=ct.CDLL(str(HERE/'integrate.so'));_R.integrate.argtypes=[ct.c_int]*4+[ct.c_void_p]*3;_R.integrate.restype=None
OLDMODE=dict(single='single',dense='dense',fusion='fusion4',perfect='perfect',reversed='dense')
def reverse(r):
    """Transpose every image rotation. For exact or gyro input the matching sensor streams are inverted as well."""
    q=dict(r);L=r['L'].copy()
    if len(L):L[:,4:]=L[:,4:].reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)
    q['L']=L;return q
def soft_cost(r,mode):
    p=study.prepare(r);return p,study.motion(p,OLDMODE[mode],OLD)[0]
def soft(r,mode,b=None,w=None):
    b=OLD['b'] if b is None else b;w=OLD['w'] if w is None else w
    if not r['V'].any():return np.zeros(r['P'].shape[1])
    p,c=soft_cost(r,mode);return study.score(p,c,b,w)
def rigid(r,mode,bank,cfg=None,N=720,side=3):
    """Log evidence for every score weight, summed over connected runs (trajectory/pack.py and run.py)."""
    if not r['V'].any():return np.zeros((5,len(bank)))
    p=study.prepare(r);T,ok,*_=study.chain(p,OLDMODE[mode],OLD['alpha'],OLD['gate']);runs=[]
    for i in p['idx']:
        if not runs or not all(ok[runs[-1][-1]:i]):runs.append([])
        runs[-1].append(i)
    h=np.ascontiguousarray(bank,'d');out=np.zeros((5,len(h)))
    for seq in runs:
        q=[]
        for i in seq:
            a=rays(r['edge'][i],r['f'][i]).copy();a[:,:3]=a[:,:3]@(T[seq[0]].T@T[i]).T;q.append(a)
        q=np.ascontiguousarray(np.vstack(q));a=np.empty((len(h),N*side*side));_R.integrate(len(q),len(h),N,side,ptr(q),ptr(h),ptr(a))
        m=a.max(1);out+=np.stack([b*m+np.log(np.exp(b*(a-m[:,None])).mean(1)) for b in SCALES])
    return out
def rigid_z(r,mode,bank):
    i,a=RIGID['single' if mode=='single' else 'dense'];return a*rigid(r,mode,bank)[i]
