"""Numerical derivative and zero-motion checks."""
import infer as s
import numpy as np
from bundle import linear,residual,unit,exp
rng=np.random.default_rng(412)
R=exp(rng.normal(size=(4,3))*.3)
c=np.arange(4)
t=np.array([0,1,0,1])
x=unit(rng.normal(size=(4,3)))
u=unit(rng.normal(size=(2,3)))
rho=np.array([.3,.15])
v,C,P,B=linear(R,.3,u,rho,c,t,x)
a=rng.normal(size=(4,3))
q=rng.normal(size=(2,3))
def fn(h):
    return residual(R@exp(-h*a),.3+h,unit(u+h*(B@q[:,:2,None])[...,0]),rho+h*q[:,2],c,t,x)
jac=(C@np.c_[a,np.ones(4)][...,None]+P@q[t,:,None])[...,0]
assert np.allclose(jac,(fn(1e-6)-fn(-1e-6))/2e-6,atol=1e-7)
if __name__=='__main__':
    s.verify()
    sd=s.json.loads(s.Path('fit.json').read_text())['sd']
    vals=[]
    for m in (1,3,5,7):
        for j in range(12):
            obs,_=s.sim.tracks(m,j,0,jitter=0)
            tr,te=s.split(obs,j)
            vals.append(s.b.fit(12,tr,True,depth_sd=sd)[1])
    print('exact zero translation control metres, median/90th/max',np.percentile(vals,[50,90,100]))
