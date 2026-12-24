"""Joint pose, camera-center and inverse-depth refinement. Run in joint_gp/."""
import sys
sys.path.insert(0,'../ground_gp')
from posterior import *

def data(m):
    with chdir('../ground_gp'):
        if not Path(f'rays{m}.npz').exists() or not Path(f'../structure/cloud{m}.npz').exists():prepare(m)
        return scenes(m)

def motion_prior():
    angles=[];translations=[];radius=[]
    for m in train:
        cloud=np.load(f'../structure/cloud{m}.npz')
        step=int(cloud['step'])
        _,query=synthetic(m,step)
        for j in range(12):
            obs,pts,C,R=simulate(m,j,query[j:j+1],step)
            tr,_=base.split(obs,j)
            F,r=b.fit(12,tr,True,depth_sd=.02)
            truth=base.sim.radius_for(m,j)
            radius.append(r-truth)
            translations.extend((C-truth*b.forward(R)).ravel())
            for part in base.components(12,tr)[1]:
                if len(part)<2:continue
                x=R[part].reshape(-1,3);y=F[part].reshape(-1,3)
                u,_,vt=np.linalg.svd(x.T@y)
                W=(x@u@vt).reshape(-1,3,3).transpose(0,2,1)@F[part]
                angles.extend((.5*(W-W.transpose(0,2,1)))[:,[2,0,1],[1,2,0]].ravel())
    return [float(np.median(np.abs(v))/.67449) for v in [angles,translations,radius]]

def exp_left(w):
    # SO(3) left Jacobian, stable near zero.
    theta=b.norm(w)[...,None]
    K=b.skew(w)
    return (np.eye(3)+K*(.5*np.sinc(theta/(2*np.pi))**2)+
            K@K*np.where(theta<1e-4,1/6,(theta-np.sin(theta))/theta.clip(1e-6)**3))

class Problem:
    def __init__(self,s,cfg,hold,mode='joint'):
        self.s=s
        self.sig=cfg['sigma']
        self.c=s['obs'][:,0].astype(int)
        self.f=int(self.c.max())+1
        self.n=len(s['n'])
        self.a=s['a'];t=s['t']
        select=np.arange(len(t))!=self.a[t]
        if hold:select&=np.arange(len(t))!=s['end'][t]
        self.i=np.flatnonzero(select)
        self.t=t[select];self.first=self.a[self.t]
        self.forward=s['C']/max(s['radius'],1e-8)
        self.size=self.n+6*self.f+1
        scale=np.array(cfg['motion'])
        if mode in ['fixed','translation']:scale[0]=0
        if mode in ['fixed','rotation']:scale[1:]=0
        self.rot,self.move,self.rad=scale
        K=kernel(s,cfg['prior'],'fixed')[0]*cfg['strength']**2
        if mode=='independent':K=np.diag(np.diag(K))
        self.L=np.linalg.cholesky(K)
        self.prec=np.linalg.inv(K)
        self.mu=np.r_[s['rho'],np.zeros(self.size-self.n)]
        self.sd=np.sqrt(K.diagonal())
    def geometry(self,z):
        v=z[self.n:-1].reshape(-1,6)
        w=self.rot*v[:,:3]
        R=b.exp(w)
        d=np.einsum('nij,nj->ni',R[self.c],self.s['d'])
        C=self.s['C']+self.move*v[self.c,3:]+self.forward*(self.rad*z[-1])
        return d,C,w
    def linear(self,z,jac=True):
        d,C,w=self.geometry(z)
        a,i,t=self.first,self.i,self.t
        D=C[a]-C[i]
        p=d[a]+z[t,None]*D
        h=b.unit(p)
        err=h-d[i]
        if not jac:return err
        A=(np.eye(3)-h[:,:,None]*h[:,None,:])/b.norm(p)[:,:,None].clip(1e-9)
        J=np.zeros((len(i),3,self.size))
        row=np.arange(len(i))
        J[row,:,t]=np.einsum('nij,nj->ni',A,D)
        J[:,:,-1]=np.einsum('nij,nj->ni',A,self.forward[a]-self.forward[i]) * (self.rad*z[t,None])
        rot=-b.skew(d)@exp_left(w)[self.c]*self.rot
        def put(ids,M):
            cols=self.n+6*self.c[ids,None]+np.arange(6)
            J[row[:,None],:,cols]+=M.transpose(0,2,1)
        trans=A*(z[t]*self.move)[:,None,None]
        put(a,np.concatenate([A@rot[a],trans],axis=2))
        put(i,np.concatenate([-rot[i],-trans],axis=2))
        return err,J.reshape(-1,self.size)
    def cost(self,z):
        v=z-self.mu
        e=self.linear(z,False)
        return 4*np.log1p((e*e).sum(1)/(4*self.sig**2)).sum()+v[:self.n]@self.prec@v[:self.n]+v[self.n:]@v[self.n:]
    def normal(self,z):
        e,J=self.linear(z)
        h=1/np.sqrt(self.sig**2+(e*e).sum(1)/4)
        H=J*h.repeat(3)[:,None]
        G=H.T@H
        G[:self.n,:self.n]+=self.prec
        G[np.diag_indices(self.size)]+=np.r_[np.zeros(self.n),np.ones(self.size-self.n)]
        grad=z-self.mu
        grad[:self.n]=self.prec@grad[:self.n]
        return G,grad+H.T@(e*h[:,None]).ravel()
    def solve(self):
        z=self.mu.copy();loss=self.cost(z)
        for _ in range(7):
            G,g=self.normal(z)
            step=-np.linalg.solve(G,g)
            for scale in [1.,.5,.25,.125,.0625]:
                v=z+scale*step
                v[:self.n]=v[:self.n].clip(0,1)
                score=self.cost(v)
                if score<loss:
                    z=v;loss=score
                    break
            else:break
        return z
    def predict(self,z):
        d,C,_=self.geometry(z)
        a,i=self.a,self.s['end']
        return np.linalg.norm(b.unit(d[a]+z[:self.n,None]*(C[a]-C[i]))-d[i],axis=1)
    def posterior(self,z):
        G,_=self.normal(z)
        return np.linalg.inv(G)[:self.n,:self.n]
    def contrast(self,z,V,shift):
        # Exponential tilt of the Gaussian prior, integrated under local posterior.
        v=shift@self.prec
        value=v@(z[:self.n]-self.mu[:self.n])-.5*np.sum(v*(shift-v@V),axis=1)
        return value.reshape(-1,5)/self.n
