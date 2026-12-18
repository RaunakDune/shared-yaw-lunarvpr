from trial import *
if lock.exists():verify()
rng=np.random.default_rng(42)
a=b.unit(rng.normal(size=(15,3)))
x=np.vstack([a,a@b.exp(np.array([[.2,-.4,.3]]))[0]])
d=dict(pair=np.arange(30).reshape(2,-1),frame=np.repeat([0,1],15),rays=x,F=2)
assert consensus(d,np.ones(15,bool)).all()
assert not consensus(d,np.arange(15)<3).any()
assert appearance(np.array([[.5,.2,8],[.8,.4,2]]),1)[0]>1
assert appearance(np.array([[.5,.2,8],[.8,.4,2]]),1)[1]<1
assert np.isfinite(appearance(np.array([[0,0,0]]),1)).all()
print('Rotation and appearance tests passed')
