"""Range-conditioned parallax likelihood. Row rays and east, up, north axes."""
import sys
sys.path.insert(0,'../multibase')
import geometry as g
from geometry import np,b,base,p,e,opt,Path,chdir,offset,initial,sample
bank=np.load('ridgebank.npz')
near=np.geomspace(1.2,100,44)
radii=np.linspace(0,.9,19)
def distances(m):
    return np.r_[near,np.geomspace(110,32000 if m<8 else 45000,40)]

def maps(m):
    step=5 if m==17 or (m<8 and m//2%2) else 2
    if m<8:grid,q=g.synthetic(m,step)
    else:grid=np.load('../multibase/nac_tiles.npz')[str(m)].astype(float);q=None
    off=np.tile(offset,(len(grid),1))
    # Precompute angular upper envelope. A flat segment carries no new probability.
    az=np.arange(720)[:,None]*np.pi/360
    local=[]
    for h,(x,z) in zip(np.repeat(grid,5,0),off):
        eye=sample(h[None],step,np.array([x]),np.array([z]))[0]+1.6
        y=sample(h[None],step,(x+near*np.sin(az))[None],(z+near*np.cos(az))[None])[0]
        local.append(np.arctan2(y-eye,near))
    far=bank[str(m)].reshape(-1,720,40)*.0001
    env=np.maximum.accumulate(np.concatenate([np.stack(local),far],axis=2),axis=2)
    assert np.isfinite(env).all()
    return env,q,step

def hits(env,D,width):
    # Logistic marginal over an angular elevation perturbation shared along each ray.
    az=np.arctan2(D[...,0],D[...,2])*360/np.pi
    i=np.floor(az).astype(int)
    a=(az-i)[...,None]
    u=np.arange(len(env))[:,None]
    lim=env[u,i%720]*(1-a)+env[u,(i+1)%720]*a
    elev=np.arcsin(D[...,1:2].clip(-1,1))
    cdf=1/(1+np.exp(np.clip((elev-lim)/width,-60,60)))
    return np.diff(cdf,axis=2,prepend=0.),np.cos(elev[...,0])

def synth(m,j,q,step):
    obs,pts,C,R=g.simulate(m,j,q,step)
    rng=np.random.default_rng(62423+100*m+j)
    # Additional far points from first crossings of the perturbed query surface.
    F=bank['q'+str(m)][j].astype(float)*.0001
    t,k=np.where((np.diff(F,axis=1,prepend=F[:,:1])>.0005)&(distances(m)[None,44:]>500))
    az=t*np.pi/360
    r=distances(m)[44+k]
    world=np.stack([r*np.sin(az),r*np.tan(F[t,k]),r*np.cos(az)],1)
    v=(world[None]-C[:,None])@R.transpose(0,2,1)
    xy=v[:,:,:2]/np.maximum(v[:,:,2:],.01)
    good=(v[:,:,2]>0)&(abs(xy)<.444).all(2)
    sel=rng.permutation(np.flatnonzero(good.sum(0)>=2))[:200]
    ii,cam=np.where(good[:,sel].T)
    ray=b.unit(np.c_[xy[cam,sel[ii]]+rng.normal(0,.0016,(len(cam),2)),np.ones(len(cam))])
    allobs=np.r_[obs,np.c_[cam,ii+len(pts),ray]]
    xyz=np.r_[pts,world[sel]]
    # Entire mismatched tracks, independently of the earlier measurement noise.
    bad=rng.random(len(xyz))<.09
    last=np.flatnonzero(np.r_[np.diff(allobs[:,1])>0,True])[bad]
    allobs[last,2:]=b.unit(allobs[last,2:]+rng.normal(0,.08,(len(last),3)))
    labels=np.where(bad,2,(np.arange(len(xyz))>=len(pts)).astype(int))
    return allobs,xyz,C,R,labels

def endpoints(obs,R):
    c,t=obs[:,:2].astype(int).T
    H=b.forward(R)
    span=np.full(t.max()+1,-1.)
    a=np.zeros(len(span),int);z=a.copy()
    for i,j in b.pair_indices(t):
        s=np.linalg.norm(H[c[i]]-H[c[j]],axis=1)
        ok=s>span[t[i]]
        kk=t[i[ok]]
        a[kk]=i[ok];z[kk]=j[ok];span[kk]=s[ok]
    return a,z

def parallax(obs,R,Q,env,m,width):
    a,z=endpoints(obs,R)
    i,j=obs[a,0].astype(int),obs[z,0].astype(int)
    rays=obs[a,2:]
    D=np.einsum('ni,nkij->knj',rays,Q[i])
    W,cos=hits(env,D,width)
    x=b.world(R,i,rays);y=b.world(R,j,obs[z,2:])
    h=b.forward(R)
    return W,cos,x,y,h[i]-h[j],a

def likelihood(x,y,delta,distance,cos):
    # Cosine conversion to slant range. Use local relative orientations for motion.
    inv=cos[:,None]/distance[None]
    ratio=radii[:,None,None]*inv[None]
    pred=b.unit(x[None,:,None,:]+ratio[...,None]*delta[None,:,None,:])
    err=((pred-y[None,:,None,:])**2).sum(-1)
    return 1/(1+err/.006**2)**1.5

def infer(obs,R,Q,env,m,width,n,debug=False):
    W,cos,x,y,delta,a=parallax(obs,R,Q,env,m,width)
    # Use the candidate median elevation factor only for conversion of range units.
    dist=distances(m)
    L=likelihood(x,y,delta,dist,np.median(cos,axis=0))
    def parts(w,l):
        return np.einsum('ktd,rtd->krt',w,l,optimize=False)
    A=parts(W[:,:,:44],L[:,:,:44]);F=parts(W[:,:,44:],L[:,:,44:])
    floor=.015
    def score(V):
        s=np.log(floor+V).mean(-1)*n
        return s.max(1),s.argmax(1)
    out={'full':score(A+F),'near':score(A),'far':score(F),
         'static':score((A+F)[:,:1]),'shift':score(parts(np.roll(W,12,axis=2),L))}
    # Offset permutation preserves station sizes and the observation rays.
    out['wrong']=score(parts(np.roll(W,5,axis=0),L))
    if debug:return out,(A,F,L,W,a,floor)
    return out
