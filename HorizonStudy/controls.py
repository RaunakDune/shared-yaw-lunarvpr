"""Identical NetVLAD backbone, pitch bias on contour channel, parallax and null controls."""
import numpy as np, sys, time
from pathlib import Path
from scipy.special import logsumexp
from match import d,ridge,terrain,f

def horizon(R):
    _,u,v,g,_,dp,_=R
    return 24*(.45*u+.25*v+.15*g+.15*dp)
def run(seed):
    name=Path(f'n{seed}.npz')
    for _ in range(400):
        if name.exists():break
        time.sleep(3)
    time.sleep(1)
    F=np.load(name)
    n=F['v2nv'].shape[1]
    S=F['v2nv']
    base=np.load(f'm{seed}.npz')
    assert np.max(abs(S-base['v2nv']))<1.e-4
    B=terrain(F['bands'],n)
    e=F['edge']
    H=horizon(ridge(e,n))
    prior=-.5*(d/11)**2
    def M(z):return logsumexp(z+prior,axis=-1)-logsumexp(prior)
    T=[b*w for b,w in zip(B,[10,10,6,4])]
    G=sum(T)
    out=dict(nshared=M(H+G),nindep=M(H)+M(G),nground=M(G),nfree=M(H)+sum(M(t) for t in T),
             nreversed=M(H+G[:,:,::-1]),nzero=(H+G)[:,:,56],nmax=(H+G+prior).max(-1))
    e[n:]+=4
    out['nbias']=M(horizon(ridge(e,n))+G)
    # Inverse range on flat ground is approximately (v-cy)/(height*f).
    # A single lateral translation offsets all four bands in proportion to this inverse range.
    rows=np.array([64,96,136,200])
    scores=[]
    for tx in [-.75,-.375,0.,.375,.75]:
        shifts=np.rint(2*np.rad2deg(np.arctan(tx*np.maximum(rows-72,0)/(1.5*f)))).astype(int)
        valid=np.all(np.abs(d[:,None]+.5*shifts)<=28,axis=1)
        z=H.copy()
        for b,k in zip(T,shifts):z+=np.roll(b,-k,axis=-1)
        # Renormalize the yaw prior on valid overlaps per translation hypothesis.
        z[:,:,~valid]=-np.inf
        scores.append(logsumexp(z+prior,axis=-1)-logsumexp(prior[valid]))
    out['nparallax']=logsumexp(np.stack(scores),axis=0)-np.log(5)
    np.savez(f'c{seed}.npz',**out)
    print(seed,'controls done')
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):
        if not Path(f'c{s}.npz').exists():run(s)

