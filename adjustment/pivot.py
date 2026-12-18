"""Analytical pinhole control and identical-edge diagnostic. No retrieval."""
from bias import *

def orbit(radius):
    # Two cameras at the same height, 15 degree sweep, optical axis pitched down.
    yaw=15
    A=s.rotation([0,-12,0])
    B=s.rotation([yaw,-12,0])
    base=radius*(s.rotation([yaw,0,0])[2]-[0,0,1])
    u,v=np.meshgrid(np.linspace(-.45,.45,130),np.linspace(-.45,.45,130))
    x=unit(np.c_[u.ravel(),v.ravel(),np.ones(u.size)])
    rays=x@A
    # Flat ground, skyward bearings assigned distant landmarks at 2 km.
    distance=1.6/np.maximum(-rays[:,1],.0008)
    y=unit(rays*distance[:,None]-base)@B.T
    ok=(abs(y[:,:2]/y[:,2:])<.45).all(1)
    out=[]
    for sign in [1,-1]:
        k=ok&(sign*x[:,1]>0)&(sign*y[:,1]>0)
        U,_,V=np.linalg.svd(x[k].T@y[k])
        R=U@V
        assert np.linalg.det(R)>.99
        out.append(axis(np.r_[0,0,0,0,R.ravel()][None])[0])
    return out

def paired(m):
    groups,E,f,L,T=inputs(m)
    Z=np.load(f'strata{m}.npz')['links']
    maps=[{tuple(r[:2]):r for r in Z[Z[:,0]==k,1:]} for k in (0,1)]
    keys=sorted(maps[0].keys() & maps[1].keys())
    A,B=[np.stack([d[k] for k in keys]) for d in maps]
    # Same confidence, pair graph, image samples and candidate DEM in each arm.
    A[:,2:4]=B[:,2:4]=[10,.002]
    y=s.p.labels(m,groups)
    bank=Bank(T)
    rows=[]
    for ids,t in zip(groups,y):
        a,b=[residuals(ids,E,f,Z,bank,t) for Z in [A,B]]
        if min(a[0],b[0])>=.75*len(ids):rows.append([a[2],b[2]])
    print(m,'paired edges',len(keys),'eligible sweeps',len(rows),'upper and lower bias',np.median(rows,axis=0),
          'upper smaller abs',sum(abs(a)<abs(b) for a,b in rows))

if __name__=='__main__':
    for r in (0,.2,.4,.6):print('pivot',r,'axis tilt upper lower',np.round(orbit(r),3))
    for m in (15,16,17):paired(m)
