"""Triangulate before consulting the candidate DEM. East, up, north coordinates."""
from contextlib import chdir
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'../surface_ba')
with chdir('../surface_ba'):
    sys.path[0]=str(Path.cwd())
    from surface import b,opt,base,p,e,offset,tiles,sample

def triangulate(c,t,d,C):
    # Directional least squares. Eliminate the transverse uncertainty along each ray.
    proj=np.eye(3)-d[:,:,None]*d[:,None,:]
    n=t.max()+1
    add=lambda x:b.aggregate(t,x,n)
    A=add(proj)
    mu=add(C[c])/np.bincount(t)[:,None]
    rhs=add((proj@(C[c]-mu[t])[...,None])[...,0])
    point=mu+np.linalg.solve(A+1e-10*np.eye(3),rhs[...,None])[...,0]
    v=point[t]-C[c]
    err=np.sqrt(add(((b.unit(v)-d)**2).sum(1))/np.bincount(t))
    anchor=np.flatnonzero(np.r_[True,np.diff(t)>0])
    r=np.sum(v[anchor]*d[anchor],1)
    lever=np.sqrt(add(np.sum(np.cross(d,C[c]-mu[t])**2,axis=1)))
    baseline=np.zeros(n)
    for i,j in b.pair_indices(t):
        np.maximum.at(baseline,t[i],np.linalg.norm(C[c[i]]-C[c[j]],axis=1))
    return r,err,lever,baseline,anchor

def cloud(tr,R,radius,short=False):
    c,t=tr[:,:2].astype(int).T
    if short:
        start=np.flatnonzero(np.r_[True,np.diff(t)>0])
        k=np.sort(np.r_[start,start+1])
        tr,c,t=tr[k],c[k],t[k]
    C=radius*b.forward(R)
    r,err,lever,span,i=triangulate(c,t,b.world(R,c,tr[:,2:]),C)
    return np.c_[c[i],tr[i,2:],r,err,lever,span]

def evidence(X,R,radius,g,step,aware=True,sign=1,scale=None):
    # Average bounded consistency across valid points. Preserve weak support as weak evidence.
    N=len(R)
    if not len(X):return np.zeros(R.shape[1])
    use=(X[:,4]>1)&(X[:,4]<100)&(X[:,5]<.02)&(X[:,6]>.005)
    if not use.any():return np.zeros(R.shape[1])
    i,x,y,z,r,err,lever,span=X[use].T
    i=i.astype(int)
    d=np.einsum('ni,nkij->knj',X[use,1:4],R[i])
    C=radius*b.unit(R[i,:,2].transpose(1,0,2)*[1,0,1])
    P=C+r[None,:,None]*d
    off=np.tile(offset,(len(g),1))
    a,h=off.T[:,:,None]
    grid=np.repeat(g,5,0)
    H=sample(grid,step,a+sign*P[...,0],h+sign*P[...,2])
    eye=sample(grid,step,a,h)+1.6
    diff=eye+P[...,1]-H
    sigma=np.hypot(.18+.024*r,.004*r*r/lever*(.06+abs(d[...,1])))
    w=1/(1+(err/.005)**2)
    if aware:
        w*=1/(1+(.004*r/lever)**2)/(1+((scale or step)/r)**2)
    return N*((1/(1+(diff/sigma)**2)-.5)*w).sum(1)/len(X)

def coarse(grid,step):
    # Box filter over approximately 50 m before resampling on a 50 m lattice.
    k=round(50/step)
    grid=np.pad(grid,((0,0),(1,1),(1,1)),mode="edge")
    a=np.arange(-4,5)*k+grid.shape[1]//2
    h=k//2
    return np.stack([np.stack([np.nanmean(grid[:,i-h:i+h+1,j-h:j+h+1],(1,2))
                               for j in a],1) for i in a],1)

def initial(data,ids,tr):
    n=len(ids)
    R,r=b.fit(n,tr,True,depth_sd=.02)
    C,_=base.components(n,tr)
    data[3]['pivot']=np.array([np.r_[ids[i],ids[i+1],C[i,i+1],0,(R[i]@R[i+1].T).ravel()]
                        for i in range(n-1) if C[i,i+1]>=4]).reshape(-1,13)
    raw,pose,_=opt.solve_group(data,ids,{'pivot':[(4,10)],'zero':[(0,1)]})
    return R,r,raw['pivot_4_10'].ravel(),opt.rotations(pose['pivot_4_10'].reshape(n,-1,3)),raw['zero_0_1']

def synthetic(m,step):
    # Simulated unresolved relief has common and query-only components.
    rng=np.random.default_rng(61350+m)
    u=np.arange(-225,226,step)
    u=np.arange(-224,225,2) if step==2 else u
    x,y=np.meshgrid(u,-u)
    def up(g):
        return sample(g.astype(float),80,x[None],y[None])
    gt,obs=up(tiles[str(m)]),up(tiles['q'+str(m)])
    for period,amp in [(105,1.1),(42,.43),(18,.13)]:
        for _ in range(4):
            a=rng.random((12,1,1))*np.pi
            phase=rng.random((12,1,1))*2*np.pi
            z=(np.sin(a)*x+np.cos(a)*y)*2*np.pi/period+phase
            gt+=amp*.5*np.sin(z)
            obs+=amp*.5*np.sin(z+rng.normal(0,.22,(12,1,1)))
    return gt,obs

def simulate(m,j,grid,step):
    truth=np.load(f'../panorama/pset{m}.npz')['truth'][j]
    R=opt.rotations(truth[:,:3])
    rng=np.random.default_rng(79402+100*m+j)
    rad=base.sim.radius_for(m,j)
    C=rad*b.forward(R)+rng.normal(0,.012,(len(R),3))
    gx,gz=truth[0,5:7]
    eye=sample(grid,step,np.array([gx]),np.array([gz]))[0]+rng.uniform(1.42,1.78)
    az=rng.uniform(0,2*np.pi,7000)
    r=np.exp(rng.uniform(np.log(2),np.log(85),len(az)))
    x,z=r*np.sin(az),r*np.cos(az)
    y=sample(grid,step,x[None]+gx,z[None]+gz)[0]-eye
    y+=rng.normal(0,.08,len(x))+.12*np.sin(x/3)*np.cos(z/4)
    pts=np.stack([x,y,z],1)
    v=(pts[None]-C[:,None])@R.transpose(0,2,1)
    xy=v[:,:,:2]/np.maximum(v[:,:,2:],.01)
    good=(v[:,:,2]>0)&(abs(xy)<.444).all(2)&(rng.random(xy.shape[:2])>.12)
    xy+=rng.normal(0,.0014,size=xy.shape)
    bad=rng.random(good.shape)<.04
    xy[bad]+=rng.normal(0,.036,size=(bad.sum(),2))
    chosen=rng.permutation(np.flatnonzero(good.sum(0)>=2))[:450]
    t,i=np.where(good[:,chosen].T)
    obs=np.c_[i,t,b.unit(np.c_[xy[i,chosen[t]],np.ones(len(i))])]
    return obs,pts[chosen],C,R
