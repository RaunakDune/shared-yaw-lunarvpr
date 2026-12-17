"""Compute only per-image-pair evidence. Never inspect a query pose during matching."""
import ctypes as ct, numpy as np, sys, time
from pathlib import Path
from scipy.special import logsumexp,softmax
from scipy.interpolate import interp1d
from threadpoolctl import threadpool_limits
from scipy.ndimage import gaussian_filter1d
f=160/np.tan(np.deg2rad(35))
angle=np.arange(-34.75,35,.5)
d=np.arange(-28,28.1,.5).astype('f')
def ridge(edge,n):
    alpha=np.rad2deg(np.arctan((np.arange(320)-159.5)/f))
    h=np.ascontiguousarray(interp1d(alpha,72-edge)(angle)*np.cos(np.deg2rad(angle)),dtype='f')
    out=np.empty((len(h)-n,n,len(d),7),'f')
    op=ct.CDLL('./ridge.so').ridge
    op.restype=None
    op(ct.c_void_p(h.ctypes.data),n,len(h)-n,ct.c_void_p(out.ctypes.data))
    return out.transpose(3,0,1,2)
def terrain(bands,n):
    # Interpolate patch columns onto a uniform bearing grid. Remove positional mean.
    a=np.rad2deg(np.arctan((np.arange(20)-9.5)*16/f))
    grid=np.arange(-33.25,34,3.5)
    b=bands.astype('f')
    b-=b[:n].mean(0)
    b=interp1d(a,b,axis=2,fill_value='extrapolate')(grid).astype('f')
    b/=np.maximum(1.e-6,np.linalg.norm(b,axis=-1,keepdims=True))
    # Inner products averaged over exactly overlapping columns.
    scores=[]
    for i in range(4):
        B=b[:,i].copy()
        S=[]
        with threadpool_limits(limits=4,user_api='blas'):
            for k in range(-8,9):
                q=B[n:,max(k,0):min(20,20+k)]
                ref=B[:n,max(-k,0):min(20,20-k)]
                S.append((q.reshape(len(q),-1)@ref.reshape(n,-1).T)/q.shape[1])
        scores.append(interp1d(np.arange(-8,9)*3.5,np.stack(S,-1))(d).astype('f'))
    return np.stack(scores)
def summarize(R,B):
    rm,u,v,g,sd,dp,c=R
    H=.45*u+.25*v+.15*g+.15*dp
    prior=-.5*(d/11)**2
    hp=24*H+prior
    A=softmax(hp,axis=-1)
    out={'rms':rm.max(-1),'h':logsumexp(hp,axis=-1),'u':u.max(-1),'v':v.max(-1),'grad':g.max(-1),'sd':sd.max(-1),'dot':dp.max(-1),'curve':c.max(-1),
         'hgap':H.max(-1)-H.mean(-1),'hyaw':abs(d[hp.argmax(-1)]),'conf':A.max(-1)}
    def expect(x): return (A*x).sum(-1)
    for key,M in [('fine',u),('med',v),('slope',dp),('rough',c),('error',rm)]:
        out['E'+key]=expect(M)
    for i,t in enumerate([*B,B.mean(0)]):
        p='b'+str(i)
        out[p+'peak']=t.max(-1)
        out[p+'avg']=t.mean(-1)
        out[p+'lock']=expect(t)
        out[p+'diff']=expect(t)-t.mean(-1)
        out[p+'loss']=expect(t)-t.max(-1)
        out[p+'yaw']=abs(d[t.argmax(-1)]-d[hp.argmax(-1)])
        out[p+'joint']=logsumexp(hp+20*t,axis=-1)
    # log evidence ratio, one common yaw vs independent yaw in each channel
    marginal=lambda s:logsumexp(prior+s,axis=-1)-logsumexp(prior)
    s=24*H
    total=0.
    for i,t in enumerate(B):
        z=t*[10,10,6,4][i]
        total=total+z
        out['gain'+str(i)]=marginal(s+z)-marginal(s)-marginal(z)
    out['shared']=marginal(s+total)
    out['indep']=marginal(s)+marginal(total)
    out['ground']=marginal(total)
    out['agree']=out['shared']-out['indep']
    return out
if __name__=='__main__':
    for seed in map(int,sys.argv[1:]):
        if Path(f'm{seed}.npz').exists():continue
        for _ in range(200):
            if Path(f'f{seed}.npz').exists():break
            time.sleep(5)
        time.sleep(1)
        t=time.time()
        F=np.load(f'f{seed}.npz'); n=F['v2nv'].shape[1]
        R=ridge(F['edge'],n)
        print(seed,'ridge',time.time()-t)
        B=terrain(F['bands'],n)
        out=summarize(R,B)
        np.savez(f'm{seed}.npz',**out,**{k:F[k] for k in ['v2nv','v2ot','zs','poses','cond']})
        print(seed,'done',time.time()-t)

