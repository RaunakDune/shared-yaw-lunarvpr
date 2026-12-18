from scale import *
# Monotone angular envelope gives nonnegative first-intersection probabilities.
env=np.broadcast_to(np.linspace(-1,1,84),(1,720,84))
D=b.unit(np.array([[[0.,0.,1.],[-1e-9,0.,1.]]]))
W,c=hits(env,D,.02)
assert W.min()>=0 and np.allclose(W.sum(-1),1) and np.allclose(W[0,0],W[0,1])
# Angular-only observations have a depth/baseline scaling symmetry.
x=np.array([[0.,0.,1.]])
h=np.array([[1.,0.,0.]])
y=b.unit(x+.45*h/10)
L=likelihood(x,y,h,np.array([10.,20.]),np.ones(1))
assert L[:,0,0].argmax()==9 and L[:,0,1].argmax()==18
# An exact first intersection with fixed rotation recovers a known 3D translation.
rng=np.random.default_rng(34)
d=distances(0)
for k,idx in [(18,15),(65,43)]:
    grid=np.zeros((720,len(d)))
    grid[:,:k]=-1.
    grid[:,k:]=1.
    X=b.unit(np.c_[rng.uniform(-.3,.3,(80,2)),np.ones(80)])
    t=np.geomspace(.15,6000,54)[idx]
    P=X*d[k]/np.hypot(X[:,0],X[:,2])[:,None]
    Y=b.unit(P-np.array([t,0.,0.]))
    s,gain,_,_=estimate(X,Y,grid,0,.006,0)
    assert np.isclose(s,t) and gain>0
    assert estimate(X,X,grid,0,.006,0)[0]==0
for m in [*range(8),15,16,17]:
    assert (np.diff(bank[str(m)].astype(int),axis=-1)>=0).all()
print('First-hit mass, azimuth seam, scale symmetry, static and displaced cameras, maps passed.')
