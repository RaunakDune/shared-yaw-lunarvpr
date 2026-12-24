"""Simulation-only estimation of camera-marginal residual channels."""
import sys,math
sys.path.insert(0,'../relief_limits')
from information import *
from posterior import scene
cfg0=json.load(open('../relief_limits/config.json'))
def stress(m,j,cloud,query,step):
    # Retain the original camera fit. Perturb reserved landmark observations only.
    obs,P,C,R=simulate(m,j,query[j:j+1],step)
    keep=np.random.default_rng(47231+j).permutation(len(P))%5==0
    old=P.copy()
    P=P[keep].copy()
    ray=np.load(f'../ground_gp/rays{m}.npz')[str(j)].copy()
    c,t=ray[:,:2].astype(int).T
    rng=np.random.default_rng(23601+m*113+j)
    change=(rng.random(len(P))<.18)*rng.uniform(.08,.65,len(P))
    P[:,1]+=change
    start=C[c];v=P[t]-start
    dx,dz=np.load(f'../panorama/pset{m}.npz')['truth'][j,0,5:7]
    grid=query[j:j+1]

    # Estimate eye height using the unaltered point cloud.
    eye=np.median(sample(grid,step,dx+old[None,:,0],dz+old[None,:,2])[0]-old[:,1])
    frac=np.linspace(.03,.95,32)
    path=start[:,None]+frac[None,:,None]*v[:,None]
    terrain=sample(grid,step,dx+path[None,:,:,0],dz+path[None,:,:,2])[0]
    visible=(path[:,:,1]+eye+.08>=terrain).all(1)
    clean=np.einsum('ni,nji->nj',v,R[c])
    xy=clean[:,:2]/clean[:,2:]
    visible&=(clean[:,2]>0)&(abs(xy)<.444).all(1)
    original=np.einsum('ni,nji->nj',old[keep][t]-start,R[c])
    xy+=ray[:,2:4]/ray[:,4:5]-original[:,:2]/original[:,2:]
    # Shared image displacement and a localized group of false associations.
    sector=np.floor(np.arctan2(P[t,0],P[t,2])*6/np.pi).astype(int)%12
    slip=rng.normal(0,.034,(12,12,2))*(rng.random((12,12,1))<.12)
    xy+=rng.normal(0,.0025,(12,2))[c]+slip[c,sector]
    ray[:,2:5]=b.unit(np.c_[xy,np.ones(len(t))])
    # Transport new camera rays through the existing fitted rotation.
    tr,_=base.split(obs,j)
    F,_=b.fit(12,tr,True,depth_sd=.02)
    ray[:,5:8]=b.world(F,c,ray[:,2:5])
    visible&=np.bincount(t,weights=visible)[t]>=2
    ray=ray[visible]
    if not len(ray) or not ray[:,12].any():return None
    return scene(m,j,{str(j):ray},cloud)

def entries(m):
    sets=data(m)
    cloud=np.load(f'../structure/cloud{m}.npz')
    if m<8:
        step=int(cloud['step'])
        _,query=synthetic(m,step)
    for s in sets:
        j=s['j']
        for key in (['original','stress'] if m<8 else ['original']):
            a=s if key=='original' else stress(m,j,cloud,query,step)
            args=design(a,cfg0) if a is not None else None
            if args is None:raise ValueError((m,j,key))
            A,B,y,xy,part,sel,span=args
            U,H,R=templates(a,cloud,sel)
            yield dict(m=m,j=j,domain=key,A=A,B=B,y=y,xy=xy,part=part,U=U,H=H,R=R,
                       truth=int(cloud['y'][j]),n=len(sel),track=np.repeat(np.arange(len(sel)),2*a['n'][sel]-2))

def transform(e,tau):
    A,B,y=e['A'],e['B'],e['y']
    # Symmetric whitening avoids a dependence on track ordering.
    if tau:
        xy=e['xy'];d=np.linalg.norm(xy[:,None]-xy[None],axis=2)
        K=np.exp(-d/8)*(e['part'][:,None]==e['part'][None])
        B=np.c_[B,tau*A@np.linalg.cholesky(K+np.eye(len(K))*1e-9)]
    try:
        Q,s,_=np.linalg.svd(B,full_matrices=False)
    except np.linalg.LinAlgError:
        # Same symmetric inverse square root via the left Gram matrix.
        if not np.isfinite(B).all():raise
        lam,Q=np.linalg.eigh(B@B.T)
        s=np.sqrt(lam.clip(0))
    def apply(X):return X-Q@((1-1/np.sqrt(1+s*s))[:,None]*(Q.T@X))
    V=apply(np.column_stack([y,A]))
    return V[:,0],V[:,1:],float(np.log1p(s*s).sum()/2)

def logpdf(x,param):
    kind,sd,t=param
    a=-np.log(sd)-.5*np.log(2*np.pi)
    r=(x/sd)**2
    if kind=='normal':return a-.5*r
    if kind=='student':
        return math.lgamma((t+1)/2)-math.lgamma(t/2)-.5*np.log(t*np.pi)-np.log(sd)-.5*(t+1)*np.log1p(r/t)
    return np.logaddexp(a+np.log(1-t)-r/2,a+np.log(t/10)-r/200)

def estimate(examples):
    result={}
    for tau in [0,.15,.5,1.,2.]:
        parts=[];ld=0.
        for e in examples:
            y,A,c=transform(e,tau)
            parts.append(np.stack([y,A@e['H'][e['truth']*5]]))
            ld+=c
        y,h=np.concatenate(parts,axis=1)
        for gain in [0.,.125,.25,.5,.75,1.]:
            x=y-gain*h
            for kind,grid in [('normal',[0]),('student',[1,2,4,8,16]),('mixture',[.01,.05,.1,.2,.4])]:
                if tau and kind!='student':continue
                name='spatial' if tau or gain!=1 else kind
                if name=='spatial' and kind!='student':continue
                for sd in [.5,.75,1.,1.5,2.,3.,4.,6.,8.]:
                    for t in grid:
                        p=[kind,sd,t]
                        loss=float((ld-logpdf(x,p).sum())/len(y))
                        candidate=[loss,tau,gain,p]
                        for label in ([name,'spatial'] if name=='student' else [name]):
                            if label not in result or candidate<result[label]:result[label]=candidate
                        if gain==1 and kind=='student' and ('fixed' not in result or candidate<result['fixed']):result['fixed']=candidate
    return result
if __name__=='__main__':
    sets=[e for m in train for e in entries(m)]
    print(len(sets),estimate(sets))
