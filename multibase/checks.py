from wide import *
# Three rays with unequal baselines intersect one point.
C=np.array([[0.,0,0],[.2,0,0],[2.,0,0]])
X=np.array([.3,-1.6,10.])
d=b.unit(X-C)
r,err,l,span,_=triangulate(np.arange(3),np.zeros(3,int),d,C)
assert abs(r[0]-np.linalg.norm(X))<1e-5 and err[0]<1e-6 and span[0]==2
assert l[0]>1
# Static pair rejection and recovery of translation on an ideal plane.
rng=np.random.default_rng(7)
P=np.c_[rng.uniform(-2,2,80),np.full(80,-1.6),rng.uniform(5,20,80)]
A=b.exp(np.array([.01,.08,.05]))
for dx in [0.,2.]:
    M,dist,_,_=widepair(b.unit(P),b.unit(P-[dx,0,0])@A,np.eye(3),3)
    assert abs(dist-dx)<1e-4 and bool(len(M))==bool(dx)
for m in [15,16,17]:
    g=np.load('nac_tiles.npz')[str(m)]
    step=5 if m==17 else 2
    axis=np.arange(g.shape[1])-g.shape[1]//2
    assert np.isfinite(g[:,np.hypot(axis,axis[:,None])*step<170]).all()
    assert np.isfinite(coarse(g,step)).all()
    assert np.allclose(coarse(np.ones_like(g),step),1)
print('Intersection, zero motion, translated plane and terrain coverage checks passed.')
