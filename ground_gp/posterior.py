"""Local linear inverse-depth estimation and relative map likelihood."""
from observations import *
def scene(m,j,raw,cloud):
    obs=raw[str(j)]
    obs=obs[obs[:,12]>0]
    track,t=np.unique(obs[:,1].astype(int),return_inverse=True)
    n=np.bincount(t)
    a=np.cumsum(n)-n
    end=a+n-1
    d=obs[:,5:8];C=obs[:,8:11]
    rho=np.maximum(-d[a,1]/1.6,0)
    direction=d[a][:,[0,2]]
    loc=C[a][:,[0,2]]+direction/rho.clip(.01)[:,None]
    dist=np.linalg.norm(loc[:,None]-loc[None],axis=2)
    comp=obs[a,11]
    # Project anchor bearing and baseline perpendicular to measured bearing.
    proj=lambda v:v-d*(v*d).sum(1)[:,None]
    x=proj(C[a[t]]-C)
    y=-proj(d[a[t]])
    return dict(m=m,j=j,n=n,t=t,a=a,end=end,d=d,C=C,x=x,y=y,rho=rho,dist=dist,
        same=comp[:,None]==comp[None],slope=direction/1.6,radius=float(cloud[f'r{j}']),
        truth=1/cloud[f'd{j}'][track] if m<8 else None,track=track,obs=obs)
def scenes(m):
    raw=dict(np.load(f'rays{m}.npz'))
    cloud=np.load(f'../structure/cloud{m}.npz')
    return [scene(m,j,raw,cloud) for j in range(len(raw))]
def terms(s,L):
    r=s['rho']
    a=np.hypot(.01,r/1.6)
    return [(s['slope']@s['slope'].T)*s['same'],np.outer(a,a)*np.exp(-s['dist']/L)*s['same'],np.diag(a*a)]
def train_prior(data,cap=None):
    # Profile the overall variance by Gaussian maximum likelihood.
    result=[]
    for L in [2.,8.,32.,128.]:
        blocks=[terms(s,L) for s in data]
        for slope in [0.,.1,.3,.6]:
            for noise in [.25,1.,4.]:
                ss=ld=0.;count=0
                for s,(A,B,D) in zip(data,blocks):
                    K=slope**2*A+B+noise**2*D
                    v=s['truth']-s['rho']
                    if cap is not None:
                        limit=cap*np.hypot(.01,s['rho']/1.6)
                        v=v.clip(-limit,limit)
                    z=np.linalg.solve(np.linalg.cholesky(K),v)
                    ss+=z@z
                    ld+=np.linalg.slogdet(K)[1]
                    count+=len(z)
                result.append([float(ld/count+np.log(ss/count)),L,slope,noise,float(np.sqrt(ss/count))])
    return min(result)
def kernel(s,params,key):
    _,L,slope,noise,scale=params
    A,B,D=terms(s,L)
    base=scale**2*(slope**2*A+B+noise**2*D)
    if key=='independent':base=np.diag(np.diag(base))
    # Linearized equivalent inverse-depth change for a fractional pivot change.
    h=s['rho']*(0 if key=='fixed' else .12)
    return base,np.outer(h,h)

def measurements(s,sigma,hold):
    t=s['t'];x=s['x'];y=s['y']
    include=np.arange(len(t))!=s['a'][t]
    if hold:include&=np.arange(len(t))!=s['end'][t]
    def add(z):return np.bincount(t,weights=z*include,minlength=len(s['n']))
    prec=add((x*x).sum(1))
    sd=sigma/np.sqrt(prec.clip(1e-14))
    value=add((x*y).sum(1))/prec.clip(1e-14)
    return value,sd,prec>1e-10

def solve(s,cfg,key='full',hold=True):
    base,pivot=kernel(s,cfg['capped' if key=='capped' else 'prior'],key)
    K=base+pivot
    value,sd,ok=measurements(s,cfg['sigma'],hold)
    mu=s['rho']
    delta=value-mu
    # Robust variance inflation for outlying parallax, with no last-ray access.
    variance=sd**2*np.maximum(1.,delta**2/(9*(np.diag(K)+sd**2)))**2
    idx=np.flatnonzero(ok)
    V=K[np.ix_(idx,idx)]+np.diag(variance[idx])
    W=np.linalg.inv(V)
    alpha=W@delta[idx]
    equivalent=(mu+K[:,idx]@alpha).clip(0,1)
    physical=(mu+base[:,idx]@alpha).clip(0,1)
    var=np.diag(base)-((base[:,idx]@W)*base[:,idx]).sum(1)
    return equivalent,physical,np.sqrt(var.clip(0)),idx,W,alpha

def prediction(s,q):
    f=s['a'];z=s['end']
    ray=b.unit(s['d'][f]+q[:,None]*(s['C'][f]-s['C'][z]))
    return np.linalg.norm(ray-s['d'][z],axis=1)
def geographic(s,cloud,cfg):
    j=s['j'];r=s['radius']
    Q=cloud[f'q{j}'];v=cloud[f'v{j}']
    U=beta*(v.reshape(-1,5)+opt.prior)/np.sqrt(len(Q))
    grid=cloud['grid'];step=int(cloud['step'])
    first=s['obs'][s['a']]
    idx=first[:,0].astype(int)
    D=np.einsum('ni,nkij->knj',first[:,2:5],Q[idx])
    C=r*b.unit(Q[idx,:,2].transpose(1,0,2)*[1,0,1])
    rho=np.maximum(-D[:,:,1]/1.6,0)
    P=C+D/rho.clip(.01)[:,:,None]
    g=np.repeat(grid,5,0)
    a,h=np.tile(offset,(len(grid),1)).T[:,:,None]
    H=sample(g,step,a,h)
    def mean(sign):
        height=sample(g,step,a+sign*P[...,0],h+sign*P[...,2])-H
        # First-order height perturbation at the flat-plane intercept.
        return np.nan_to_num(height).clip(-1.6,1.6)*rho/1.6*(rho>=.01)
    plus=mean(1);minus=mean(-1)
    result={}
    for k in ['full','independent','fixed','capped']:
        _,_,_,i,W,alpha=solve(s,cfg,k,False)
        def ratio(a):
            u=a[:,i]
            return (u@alpha-.5*((u@W)*u).sum(1)).reshape(U.shape)/max(1,len(i))
        result[k]=ratio(plus)
        if k=='full':result['reverse']=ratio(minus)
    return U,result

def score(U,A,w):
    return U.max(1)+(np.logaddexp.reduce(U+w*A,1)-np.logaddexp.reduce(U,1))
def fit():
    a=[s for m in train for s in scenes(m)]
    sets=[scenes(m) for m in cal]
    cfg=dict(prior=train_prior(a),capped=train_prior(a,.5))
    losses=[]
    for sigma in [.001,.002,.004,.008,.016,.032]:
        cfg['sigma']=sigma
        errs=[prediction(s,solve(s,cfg)[0])[s['n']>=3] for data in sets for s in data]
        losses.append([float(np.log1p((np.concatenate(errs)/.01)**2).mean()),sigma])
    cfg.update(sigma=min(losses)[1],angles=losses)
    examples=[]
    for m,data in zip(cal,sets):
        cloud=np.load(f'../structure/cloud{m}.npz')
        for s in data:
            U,z=geographic(s,cloud,cfg)
            examples.append((U,z['full'],cloud['y'][s['j']]))
    grid=[]
    for w in [0,.01,.05,.2,1.,4.,16.,64.]:
        zz=np.stack([score(U,A,w) for U,A,_ in examples])
        y=np.array([y for _,_,y in examples])
        grid.append([float(metrics(zz,y)[1].mean()),w])
    cfg.update(grid=grid,weight=min(grid)[1],positive=min(grid[1:])[1])
    return cfg
if __name__=='__main__':
    cfg=fit();print(cfg)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
