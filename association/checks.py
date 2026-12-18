from experiment import *

h=json.load(open('config.json'))['params']
eps,rho,keep=h
i,j=np.divmod(np.arange(4),2)
c=np.array([1.,.01,.02,.91])
x=transport(i,j,c,'uot',*h)
r=np.bincount(i,x);s=np.bincount(j,x)
assert x[1]>x[0] and x[2]>x[3]
assert np.max(abs(c+eps*np.log(x/np.where(i==j,keep,1-keep))+rho*np.log(r[i]*s[j])))<1e-9
assert transport(i,j,c+.1,'uot',*h).sum()<x.sum()
for mode in ['balanced','row']:
    z=transport(i,j,c,mode,*h,steps=500)
    assert np.allclose(np.bincount(i,z),1)
    if mode=='balanced':assert np.allclose(np.bincount(j,z),1)
i=j=np.arange(4)
assert np.allclose(transport(i,j,c,'uot',*h),transport(i,j,c,'reject',*h))
cam=np.repeat(np.arange(3),10)
i,j=support(np.random.default_rng(5).normal(size=(30,3)),cam)
assert (cam[i]==cam[j]).all() and sum(i==j)==30
assert set(zip(i,j))==set(zip(j,i))
if lock.exists():verify()
print('transport checks passed')
