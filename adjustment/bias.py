"""Diagnostic only. Uses known sites to measure elevation discrepancies."""
import sys
from contextlib import chdir
import numpy as np
sys.path.insert(0,'../spectral')
import study as s
from reconstruct import components,profile,unit
from spectrum import Bank

def inputs(m):
    with chdir('../spectral'):return s.inputs(m,m<8)

def residuals(group,E,f,links,bank,site):
    parts=[]
    for R in components(group,links):
        out=profile(R,E,f)
        if out is None:continue
        z,w=out
        dx=bank.score(z,w)[1][site]
        diff=(z-np.roll(bank.z[site],-dx))[w]
        # Full-map median as a yaw-independent control.
        parts.append((len(R),w.mean(),np.median(diff),np.median(z[w])-np.median(bank.z[site])))
    return max(parts) if parts else (0,0,np.nan,np.nan)

def axis(L):
    R=L[:,4:].reshape(-1,3,3)
    a=unit(np.stack([R[:,2,1]-R[:,1,2],R[:,0,2]-R[:,2,0],R[:,1,0]-R[:,0,1]],axis=1))
    return np.rad2deg(np.arcsin(a[:,2]*np.sign(a[:,1])))

def diagnose(m):
    groups,E,f,L,T=inputs(m)
    y=s.p.labels(m,groups)
    bank=Bank(T)
    sets=[L]
    if m>=15:
        Z=np.load(f'strata{m}.npz')['links']
        sets.extend(Z[Z[:,0]==k,1:] for k in range(3))
        up,dn=[{tuple(row[:2]):row for row in z} for z in sets[1:3]]
        keys=sorted(up.keys() & dn.keys())
        a,b=[axis(np.stack([d[k] for k in keys])) for d in (up,dn)]
        print(m,'paired upper/lower',len(keys),'median apparent axis tilt and paired difference',
              np.round([np.median(a),np.median(b),np.median(a-b),np.mean(a<b)],3))
    vals=[]
    for links in sets:
        r=np.array([residuals(g,E,f,links,bank,t) for g,t in zip(groups,y)])
        vals.append(r)
        print(m,'links, complete, median n,coverage,bias,yaw-free',len(links),sum(r[:,0]==list(map(len,groups))),
              np.nanmedian(r,axis=0).round(3))
    if m>=15:
        for r in vals[1:]:
            keep=(r[:,0]>=.75*np.array(list(map(len,groups))))&(vals[0][:,0]>=.75*np.array(list(map(len,groups))))
            if keep.any():print('same sweeps >=75%',keep.sum(),'base, subset residual',np.round([np.median(v[keep,2]) for v in [vals[0],r]],2))
    return vals[0][:,2]

if __name__=='__main__':
    for m in (15,16,17):diagnose(m)
    print('heldout textured median',np.median(np.concatenate([diagnose(m) for m in [1,3,5,7]])))
