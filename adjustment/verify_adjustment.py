"""Check SO(3), the dynamic program and the profile interpolation."""
from itertools import product
import numpy as np
import solve as opt
from bias import s
import experiment as e

def check():
    rng=np.random.default_rng(317)
    q=rng.uniform(-20,20,(4,2,3,3))
    R=opt.rotations(q)
    assert np.allclose(R[0,0,0],s.rotation(q[0,0,0]))
    assert np.allclose(R@R.swapaxes(-1,-2),np.eye(3))
    u=rng.normal(size=q.shape[:-1])
    for links in ({0:np.eye(3),2:np.eye(3)},{},dict.fromkeys(range(3),s.rotation([10,3,-1]))):
        z,k=opt.path(u,opt.relations(R,links),4,3)
        for j in range(2):
            def value(poses):
                reward=sum(u[i,j,t] for i,t in enumerate(poses))
                for i,L in links.items():
                    delta=R[i,j,poses[i]]-L@R[i+1,j,poses[i+1]]
                    d=(delta**2).sum()/2
                    reward-=4*d/(d+2-2*np.cos(np.deg2rad(3)))
                return reward
            assert abs(z[j]-max(map(value,product(range(3),repeat=4))))<1e-8
            assert abs(z[j]-value(k[:,j]))<1e-8
    groups,E,f,L,A,T=opt.load(0)
    ids=groups[0]
    v=A[ids].reshape(12,-1,48,4)[:,:,:2]
    z,_=opt.terrain(v[...,1:],E[ids],f[ids],T)
    ok=E[ids,:,1].mean(1)>=.1
    assert np.max(abs(z[ok]-v[ok,...,0]))<.05
    print('Rotation, exhaustive small-chain and correspondence checks passed')

if __name__=='__main__':check()
