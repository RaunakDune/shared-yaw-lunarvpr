"""Checks independent of Apollo outcomes."""
import itertools
from surface import *

rng=np.random.default_rng(45)
u=rng.normal(size=(4,3,2))
D=rng.normal(size=(3,3,2,2))
v,k=dp(u,D)
for i in range(3):
    def obj(s):
        return sum(u[j,i,a] for j,a in enumerate(s))+sum(D[j,i,a,b] for j,(a,b) in enumerate(zip(s,s[1:])))
    assert np.isclose(v[i],max(map(obj,itertools.product(range(2),repeat=4))))
    assert np.isclose(v[i],obj(k[:,i]))

# East and north metric interpolation including near cell boundaries.
x,y=np.meshgrid(np.arange(-3,4),np.arange(3,-4,-1))
assert np.allclose(sample((x+2*y)[None],80,np.array([40.]),np.array([-20.])),0)
R,S=[np.broadcast_to(opt.rotations(np.array([yaw,-11,2])),(5,1,3,3)) for yaw in [0,20]]
r=.4
a,c=motion(R,r)[0,0],motion(S,r)[0,0]
P=np.array([[.5,-1.6,8.2],[1.6,-1.6,14.]])
X=b.unit(P-a)@R[0,0].T
Y=b.unit(P-c)@S[0,0].T
g=np.full((1,7,7),-13.)
A=factors(R,S,r,X,Y,0,g)
for value in A.values():assert np.allclose(value,1)
z=factors(R,S,r,X,Y,0,g,'full')
assert np.allclose(z[:,:, :,0],np.linalg.norm(P-a,axis=1))
sloped=g+.5*x
assert np.all(factors(R,S,r,X,Y,0,sloped)['full']<1)
print('Exhaustive path, interpolation, reprojection, flat depth and surface sensitivity passed.')
