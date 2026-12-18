"""Fit a continuous network, compare two conditional station hypotheses per node."""
from prepare import *
from continuous_fit import fit,angles
from dataclasses import dataclass

@dataclass
class Scene:
    def __init__(self,m,s):
        with np.load(cache_file(m,s)) as a:
            self.U,self.Z,self.S=a['U'],a['Z'],a['S']
            self.y=a['y'];self.X=a['centers']
            self.conflicts=int(a['conflicts']);self.edges=int(a['edges'])
            t,test,i,c,*_=a['table'].T
            self.raw=a['table']
            self.train=test==0
            self.i=i.astype(int)
            self.t=t.astype(int)
            self.cameras,self.c=np.unique(a['table'][:,2:4].astype(int),axis=0,return_inverse=True)
            self.c=self.c.ravel()
            self.offsets=self.Z.reshape(len(self.y),-1,5).argmax(-1)
            self.best=marginal(self.Z).argmax(1)
            self.alt=np.argsort(-marginal(self.Z),axis=1)[:,1]
            self.cols=self.col(self.best)
            self.dat={int(k):a['p'+str(k)] for k in np.unique(self.i)}
            if m<8:self.truth=a['truthC'];self.D=a['truthD']
    def col(self,chosen):
        return chosen*5+self.offsets[np.arange(len(chosen)),chosen]
    def observations(self,chosen):
        cols=self.col(chosen)
        x=np.zeros((len(self.t),12))
        for k,v in self.dat.items():x[self.i==k]=v[cols[k]]
        return x
    def arrays(self,sel):
        return np.unique(self.t[sel],return_inverse=True)[1].ravel(),self.i[sel],self.c[sel]

def network(s,obs,sd,robust=True,moving=True):
    sel=s.train
    P,T,W,err,reject,loss=fit(obs[sel],*s.arrays(sel),sd,moving,robust,steps=16)
    T=np.pad(T,((0,len(s.y)-len(T)),(0,0)))
    W=np.pad(W,((0,len(s.cameras)-len(W)),(0,0)))
    return P,T,W,err,reject,loss

def details(s,obs,result,chosen):
    P,T,W,err,reject,loss=result
    sel=~s.train
    a=angles(obs[sel],*s.arrays(sel),T,W)
    idx=np.unique(s.t[sel])
    count=np.bincount(s.t)[idx]
    row=dict(test=float(np.median(a)),multi=float(np.median(a[count>=3])) if np.any(count>=3) else None,
             shift=float(np.median(np.linalg.norm(T,axis=1))),turn=float(np.rad2deg(np.median(np.linalg.norm(W,axis=1)))),
             rejected=int(reject.sum()),loss=float(loss))
    if hasattr(s,'truth'):
        row['position']=float(np.median(np.linalg.norm(s.X[s.col(chosen)]+T-s.truth,axis=1)))
        v=s.raw[sel]
        true=b.world(s.D.reshape(-1,3,3),v[:,2].astype(int)*s.D.shape[1]+v[:,3].astype(int),v[:,4:])
        fitray=b.world(b.exp(-W),s.c[sel],obs[sel,3:6])
        row['ray']=float(np.rad2deg(np.median(np.arccos(np.sum(true*fitray,1).clip(-1,1)))))
    return row,a

def contrast(s,obs,sd,solution,mode):
    # Local conditional adjustment. Leave the focus pose free, hold other poses
    # at the network estimate and re-triangulate every incident landmark.
    _,T,W,*_=solution
    out=np.zeros(len(s.y))
    for j in s.dat:
        ids=np.unique(s.t[s.train&(s.i==j)])
        if not len(ids):continue
        use=np.isin(s.t,ids)
        t,i,c=s.arrays(use)
        x=obs[use].copy()
        x[:,:3]+=T[i]
        x[:,3:6]=b.world(b.exp(-W),c,x[:,3:6])
        scores=[]
        for y in [s.best[j],s.alt[j]]:
            col=5*y+s.offsets[j,y]
            x[i==j]=s.dat[j][col,s.train[s.i==j]]
            P,dt,dw,err,reject,_=fit(x,t,i,c,sd,mode!='fixed',mode!='least',steps=8,focus=j)
            # Same bounded score for all fits, including the squared-error control.
            value=(.2+.8*x[:,-1])/(1+err/sd**2)
            mean=b.aggregate(t,value,len(ids))/np.bincount(t)
            scores.append(np.mean(mean))
        out[j]=scores[0]-scores[1]
    return out

def logits(z,delta,w):
    # Redistribute only the mass of the two leading candidates.
    x=z.copy()
    ix=np.arange(len(z))[:,None],np.argsort(-z,axis=1)[:,:2]
    v=z[ix]
    new=v+w*delta[:,None]*np.array([.5,-.5])
    x[ix]=new+(np.logaddexp.reduce(v,1)-np.logaddexp.reduce(new,1))[:,None]
    return x

def evaluate(s,sd,keys):
    obs=s.observations(s.best)
    result={};diagnostic={};errors={}
    for mode in keys:
        sol=network(s,obs,sd,robust=mode!='least',moving=mode!='fixed')
        diagnostic[mode],errors[mode]=details(s,obs,sol,s.best)
        result[mode]=contrast(s,obs,sd,sol,mode)
    return result,diagnostic,errors
