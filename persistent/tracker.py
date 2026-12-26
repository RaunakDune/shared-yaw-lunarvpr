"""Rotational visual-inertial odometry for a camera at a fixed station."""
from pathlib import Path
import numpy as np,sys,json,csv,hashlib
sys.path.insert(0,'../verify')
from motion import rotation,angle
def exp(v):
    v=np.asarray(v)
    a=np.linalg.norm(v,axis=-1)[...,None,None]
    u=v/np.maximum(a[...,0],1e-15)
    x,y,z=np.moveaxis(u,-1,0)
    a0=x*0
    K=np.stack([a0,-z,y,z,a0,-x,-y,x,a0],-1).reshape(a.shape[:-2]+(3,3))
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)
def log(R):
    u=np.stack([R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1)/2
    s=np.linalg.norm(u,axis=-1)
    a=np.arctan2(s,(np.trace(R,axis1=-2,axis2=-1)-1)/2)
    return u*(a/np.maximum(s,1e-15))[...,None]
def integrate(C,seed,scale=1.):
    # Piecewise constant body rate at 100 Hz. 25 samples per image interval.
    rng=np.random.default_rng(seed)
    B=C[:-1].transpose(0,2,1)@C[1:]
    omega=np.repeat(log(B)*4,25,axis=0)
    bias=rng.normal(0,.3,3)+rng.normal(0,.003,omega.shape).cumsum(0)
    meas=omega+scale*np.deg2rad(bias+rng.normal(0,1.,omega.shape))
    A=exp(meas*.01)
    G=[np.eye(3)]
    for j,M in enumerate(A):
        G.append(G[-1]@M)
    return np.stack(G[::25])
def gather(name):
    if name<10:
        d=np.load(f'pose{name}.npz')
        P,V=d['P'],d['vis']
        for j in range(8):
            for l in range(P.shape[1]):
                obs=np.load(f'obs{name}_{j}_{l}.npz')
                C=obs['C']
                G=integrate(C,7711+100*name+j)
                for k in [0,1]:
                    yield dict(block=name,group=j*P.shape[1]+l,station=j,texture=k,
                        sun=round(float(obs['sun'][1]),3),keys=np.arange(0,24,4),
                        V=V[j,l,k]>=.1,P=P[j,l,k],C=C,G=G,L=obs[f'L{k}'])
    else:
        d=np.load(f'../marginal/input{name}.npz')
        L=np.load(f'../verify/rotation_t{name}.npz')
        lab=np.load('../TerrainPose/labels.npz' if name==15 else f'../apollo{name}/validation.npz')
        y=np.load(f'../inverse/prior{name}.npz')['y']
        for i,p in enumerate(np.unique(lab['pan'])):
            g=np.flatnonzero(lab['pan']==p)
            g=g[np.argsort(lab['frame'][g])]
            assert len(g)==L['lengths'][i]
            keys=np.rint(np.arange(6)*len(g)/6).astype(int)
            ix=g[keys]
            yield dict(block=name,group=i,station=int(y[i]),texture=0,sun=-1,keys=keys,
                V=d['edge'][ix,:,1].mean(1)>=.1,P=d['P'][ix],C=None,G=None,L=L[str(i)])
def chain(r,mode,alpha=0.,gate=0.):
    # Each interval is chained using only frames from its chosen cadence.
    keys=r['keys'];G=r['G'];C=r['C']
    stride={'sparse':4,'half':2,'dense':1,'fusion2':2,'fusion4':1}.get(mode)
    links={(int(l[0]),int(l[1])):l[4:].reshape(3,3) for l in r['L'] if l[2]>=5 and l[3]<=.004}
    poses=[np.eye(3)];complete=[];updates=0;seen=1;errors=[]
    for a,b in zip(keys[:-1],keys[1:]):
        if stride==4 or stride is None:idx=[a,b]
        else:idx=list(range(a,b,stride))+[b]
        seen+=len(idx)-1
        valid=True;net=np.eye(3)
        for i,j in zip(idx[:-1],idx[1:]):
            link=links.get((i,j))
            if mode in ['gyro','fusion2','fusion4']:
                M=G[i].T@G[j]
                if link is not None and mode!='gyro':
                    diff=log(M.T@link)
                    if np.linalg.norm(diff)<=np.deg2rad(gate):
                        M=M@exp(alpha*diff);updates+=1
            elif mode=='perfect':M=C[i].T@C[j]
            elif mode=='single' or link is None:
                valid=False;M=np.eye(3)
            else:M=link;updates+=1
            net=net@M
        poses.append(poses[-1]@net);complete.append(valid)
        if C is not None and valid:errors.append(float(angle(net.T@C[a].T@C[b])))
    end=float(angle(poses[-1].T@C[keys[0]].T@C[keys[-1]])) if C is not None and all(complete) else None
    return np.stack(poses),np.array(complete),updates,seen,errors,end
def train(rows):
    table=[]
    for alpha in [0.,.25,.5,.75,1.]:
        for gate in [1.,3.,6.,12.]:
            end=[chain(r,'fusion4',alpha,gate)[-1] for r in rows if not r['texture']]
            table.append([float(np.mean(np.minimum(end,10)**2)),alpha,gate])
    _,alpha,gate=min(table)
    return dict(alpha=alpha,gate=gate,motion_grid=table)
