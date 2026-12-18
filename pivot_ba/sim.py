"""Paired synthetic feature tracks on rough nearby ground and distant relief."""
import numpy as np
import bundle as b
import sys
sys.path.insert(0,'../adjustment')
from solve import rotations

def tracks(m,j,radius,jitter=.012):
    truth=np.load(f'../panorama/pset{m}.npz')['truth'][j]
    R=rotations(truth[:,:3])
    rng=np.random.default_rng(77231+100*m+j)
    # An angled plane, local relief, variable height, small departures from a circle.
    h=rng.uniform(1.42,1.78)
    slope=rng.uniform(-.09,.09,2)
    centers=radius*b.forward(R)+rng.normal(0,jitter,(len(R),3))
    az=rng.uniform(0,2*np.pi,7000)
    r=np.exp(rng.uniform(np.log(1.9),np.log(1800),len(az)))
    x,z=r*np.sin(az),r*np.cos(az)
    y=-h+(x*slope[0]+z*slope[1])*np.exp(-r/80)+rng.normal(0,.08,len(r))
    y+=np.minimum(.08*r,1.5)*np.sin(x/6)*np.cos(z/4)
    y+=np.maximum(r-100,0)*.06*(1+np.cos(7*az))
    P=np.stack([x,y,z],1)
    v=(P[None]-centers[:,None])@R.transpose(0,2,1)
    xy=v[:,:,:2]/np.maximum(v[:,:,2:],.01)
    good=(v[:,:,2]>0)&(abs(xy)<.444).all(2)&(rng.random(xy.shape[:2])>.12)
    xy+=rng.normal(0,.0014,size=xy.shape)
    bad=rng.random(good.shape)<.04
    xy[bad]+=rng.normal(0,.036,size=(bad.sum(),2))
    chosen=np.flatnonzero(good.sum(0)>=2)
    rng.shuffle(chosen)
    t,i=np.where(good[:,chosen[:450]].T)
    obs=np.c_[i,t,b.unit(np.c_[xy[i,chosen[t]],np.ones(len(i))])]
    return obs,R

def radius_for(m,j):
    return [0.,.2,.4,.6][(j+m//2)%4]
