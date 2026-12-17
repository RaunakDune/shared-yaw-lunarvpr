"""Independent double precision reproduction of one GPU evidence integral per mission."""
import numpy as np,sys
sys.path.insert(0,'../perspective')
from apollo import inputs
from attitude import initialize,camera

def cpu(profile,e,f,s):
    q=camera(e,f)
    lev=initialize(q,e[:,1].astype(float))
    p0=np.rad2deg(np.arcsin(lev[1,2]))
    r0=np.rad2deg(np.arctan2(lev[1,0],lev[1,1]))
    w=e[1::3,1].astype(float)
    w[w<.05]=0
    x,y=(q[1::3,:2]/q[1::3,2:]).T
    yaw=np.arange(1440)[:,None]/4
    def residual(p,r):
        p=np.deg2rad(p[:,None])
        r=np.deg2rad(r[:,None])
        X=x*np.cos(r)-y*np.sin(r)
        Y=x*np.sin(r)+y*np.cos(r)
        Z=np.cos(p)-Y*np.sin(p)
        up=np.sin(p)+Y*np.cos(p)
        bearing=yaw+np.rad2deg(np.arctan2(X,Z))
        h=np.interp(bearing,np.arange(3600)/10,profile,period=360.)
        norm=np.hypot(X,Z)
        return h-np.rad2deg(np.arctan2(up,norm)),np.stack([Z/norm,X*np.cos(p)/norm],2),bearing
    t=np.tile([p0,r0],(1440,1))
    precision=np.diag([1/81,1/36])
    for j,scale in enumerate([3.,1.,.45,.16,s,s,s,s]):
        err,J,_=residual(*t.T)
        JW=J.transpose(0,2,1)*(3*w/(2*scale**2+w*err**2))[:,None,:]
        A=JW@J+precision
        if j<7:
            rhs=(JW@err[...,None])[...,0]-(t+[12,0])@precision
            t=np.clip(t+np.linalg.solve(A,rhs[...,None])[...,0],[-85,-110],[85,110])
    L=np.linalg.cholesky(A)
    nodes,mass=np.polynomial.hermite.hermgauss(5)
    inv=np.linalg.inv(L.transpose(0,2,1))
    z=[]
    for a,i in zip(nodes,mass):
        for b,j in zip(nodes,mass):
            p,r=(t+inv@(np.sqrt(2)*np.array([a,b]))).T
            err,_,az=residual(p,r)
            ll=forward(err,w,s,az)
            log=ll-.5*((p+12)**2/81+r*r/36)+np.log(i*j/np.pi)+a*a+b*b-np.log(np.linalg.det(L))
            z.append(np.where((abs(p)<90)&(abs(r)<180),log,-np.inf))
    return np.logaddexp.reduce(np.concatenate(z,axis=1),axis=1)-np.log(len(yaw))

def forward(err,w,s,az):
    # Same random field per conditional path, independent integration inside emissions.
    ind=np.floor(az*10+.5).astype(int)%3600
    a,b=5/6,1/6
    for j in range(len(w)):
        if w[j]>0:
            d=draws[:,ind[:,j]]
            z=err[:,j]
            vals=(1+.5*w[j]*((z+d)/s)**2)**(-1.5)/s
            v=np.vstack([(1+.5*w[j]*(z/s)**2)**(-1.5)/s,vals.mean(0),vals])
            h=(1+.5*w[j]*((z+2)/4)**2)**(-1.5)/4
        else:v=h=1.
        a,b=(.95*a+.25*b)*v,(.05*a+.75*b)*h
    q=a+b
    return np.log(np.vstack([q[:2],q[2:10].mean(0),q[10:].mean(0)]))

for m,s,k in [(15,.16,0),(16,.55,1),(17,.045,2)]:
    T,E,F=inputs(m)
    r=np.load(f'range{m}.npz')['distance'][0,0].astype(float)
    az=np.deg2rad(np.arange(3600)*.1)
    xyz=np.stack([r*np.sin(az),r*np.cos(az),r*np.tan(np.deg2rad(T[0]))],1)
    rng=np.random.default_rng(20122026+m)
    phase=xyz@(rng.normal(size=(3,256))/250)
    z=np.c_[np.cos(phase),np.sin(phase)]@rng.normal(size=(512,8))/16
    shifts=z.T*np.minimum(.25,np.rad2deg(2*np.cos(np.deg2rad(T[0]))**2/r))
    draws=np.stack([shifts,-shifts],axis=1).reshape(16,3600)
    i=np.flatnonzero(E[:,:,1].mean(1)>.5)[0]
    val=cpu(T[0],E[i],F[i],s)
    ref=np.load(f'apollo{m}.npz')['values'][i,k,0,0]
    print(m,i,'absolute log evidence differences',abs(val-ref))
    assert np.max(abs(val-ref))<.05
