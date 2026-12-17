"""Rotation elimination for pinhole horizon rays. All maps in degrees."""
import numpy as np

def wahba(C):
    # Cross moment C = sum_i w_i target_i source_i^T.
    U,s,Vt=np.linalg.svd(C)
    sign=np.linalg.det(U@Vt)
    U[..., :,2]*=np.where(sign<0,-1.,1.)[...,None]
    return U@Vt

def camera(edge,f):
    x=(np.arange(96)*5+18-255.5)/f
    y=(255.5-edge[:,0])/f
    q=np.stack([x,y,np.ones_like(x)],1)
    return q/np.linalg.norm(q,axis=1,keepdims=True)

def initialize(q,w):
    # Plane through the camera, using polarity from sky-above extraction.
    wt=w
    for scale in (3.,1.,.5):
        g=np.linalg.eigh(q.T@(q*wt[:,None]))[1][:,0]
        wt=w/(1+(q@g/np.deg2rad(scale))**2)
    if g[1]<0:g=-g
    right=np.cross(g,[0,0,1])
    right/=max(1e-12,np.linalg.norm(right))
    return np.stack([right,g,np.cross(right,g)])

def interp(T,s,a):
    j=a*10
    i=np.floor(j).astype(int)
    d=j-i
    return T[s,i%3600]*(1-d)+T[s,(i+1)%3600]*d

def angles(d):
    return (np.rad2deg(np.arctan2(d[...,0],d[...,2])),
            np.rad2deg(np.arctan2(d[...,1],np.hypot(d[...,0],d[...,2]))))

def match(T,edge,f):
    m=len(T)
    w=edge[:,1].astype(float)
    if w.mean()<.1 or np.count_nonzero(w)<3:
        return np.zeros(m),np.tile(np.eye(3),(m,1,1))
    w/=w.sum()
    q=camera(edge,f)
    az,el=angles(q@initialize(q,w).T)
    # Screen bearings using the linear tangent space of a small tilt.
    B=np.stack([np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az))],1)
    W=w/(1+(el/3)**2)
    P=np.linalg.pinv(B.T@(W[:,None]*B))@(B.T*W)
    a=np.arange(720)[:,None]*.5+az
    s=np.arange(m)[:,None,None]
    delta=interp(T,s,a)-el
    res=delta-(delta@P.T)@B.T
    cost=np.log1p((res/.25)**2)@w
    # Eight well-separated starts per station. Refine in 0.1 degree steps.
    starts=[]
    for _ in range(8):
        ix=cost.argmin(1)
        starts.append(ix)
        cost[np.arange(m)[:,None],(ix[:,None]+np.arange(-2,3))%720]=np.inf
    yaw=(np.array(starts).T[:,:,None]*.5+np.arange(-2,3)*.1).reshape(m,-1,1)
    a=np.broadcast_to(yaw+az,(m,40,96))
    wt=w
    for scale in (1.,.35,.15,.15):
        h=np.deg2rad(interp(T,s,a))
        b=np.deg2rad(a)
        target=np.stack([np.cos(h)*np.sin(b),np.sin(h),np.cos(h)*np.cos(b)],-1)
        rot=wahba(target.swapaxes(-1,-2)@(wt[...,None]*q))
        a,e=angles(q@rot.swapaxes(-1,-2))
        r=e-interp(T,s,a)
        wt=w/(1+(r/scale)**2)
    score=-(np.log1p((r/.15)**2)@w)
    best=score.argmax(1)
    return score.max(1),rot[np.arange(m),best]

def predict(scores):
    return np.where((scores==scores.max(1,keepdims=True)).sum(1)==1,scores.argmax(1),-1)

def test():
    rng=np.random.default_rng(427)
    q=rng.normal(size=(24,3))
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    R=wahba(rng.normal(size=(1000,3,3)))
    target=q@R.swapaxes(-1,-2)
    fitted=wahba(target.swapaxes(-1,-2)@q)
    assert np.allclose(np.linalg.det(fitted),1)
    assert np.max(abs(fitted-R))<1e-11
    assert np.isclose(np.linalg.det(wahba(np.diag([1.,1.,-1.]))),1.)
    print('1000 exact rotations, max matrix entry error',np.max(abs(fitted-R)))
if __name__=='__main__':test()
