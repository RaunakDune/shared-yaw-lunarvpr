from geo_fit import *
from continuous_fit import linear
rng=np.random.default_rng(582)
c=rng.normal(size=(6,3))
P=c+10*rng.normal(size=c.shape)
d=b.unit(P-c)
v=rng.normal(size=c.shape)
w=rng.normal(size=c.shape)
r0=np.ones(len(c))*10
spread=np.ones(len(c))*80
e,H,G=linear(P,c,d,r0,spread)
def f(h):
    return linear(P+h*v,c,b.world(b.exp(-h*w),np.arange(len(c)),d),r0,spread)[0]
assert np.allclose((f(1e-6)-f(-1e-6))/2e-6,(H@v[:,:,None]+G@w[:,:,None])[:,:,0],atol=1e-7)

t=np.repeat(np.arange(25),3)
i=np.tile(np.arange(3),25)
C=np.array([[-10,0,0],[0,1,0],[8,0,0.]])[i]
X=rng.uniform([-8,-3,25],[8,3,60],(25,3))
r=b.norm(X[t]-C)
D=b.unit(X[t]-C)
obs=np.c_[C,D,r*np.ones(5),np.ones(len(i))]
F=fit(obs,t,i,i)
assert np.max(abs(X-F[0]))<1e-5 and np.max(abs(F[1]))<1e-6
assert np.max(angles(obs,t,i,i,F[1],F[2]))<1e-4
obs[0,3:6]*=-1
obs[i==1,3:6]=obs[i==1,3:6]@b.exp(np.array([.01,0,0]))
F=fit(obs,t,i,i)
assert F[4][0] and np.linalg.norm(F[2])>1e-4
assert np.isfinite(F[0]).all()
z=rng.normal(size=(10,11))
assert np.allclose(logits(z,np.zeros(10),8),z)
assert np.allclose(np.exp(logits(z,rng.normal(size=10),8)).sum(1),np.exp(z).sum(1))
print('Jacobian, point recovery, held-out projection, outlier, pose update and score mass passed.')
