"""Local relief experiment. Coordinates east, up, north with camera height 1.6 m."""
import sys
sys.path.insert(0,'../joint_gp')
from bundle_gp import *
from posterior import score
from math import erf
height=1.6

def design(s,cfg,static=False):
    # Linearize all image rays about one common plane, eliminating horizontal
    # point coordinates independently by orthogonal projection per track.
    a=s['a'];r=s['rho'];c=s['obs'][:,0].astype(int)
    f=c.max()+1
    selected=np.flatnonzero((r>=1/80)&(r<=1/2))
    n=len(selected)
    D=s['d'];C=s['C'].copy()
    if static:C[:]=0
    xyz=C[a[selected]]+D[a[selected]]/r[selected,None]
    labels=s['obs'][a[selected],11]
    blocks=[];baselines=[]
    rot,move,rad=cfg['motion']
    for k,j in enumerate(selected):
        ix=np.arange(a[j],s['end'][j]+1)
        v=xyz[k]-C[ix]
        direction=b.unit(v)
        tangent=b.tangent(direction).transpose(0,2,1)
        deriv=tangent/b.norm(v)[:,None,:]
        H=deriv.reshape(-1,3)
        Q=np.linalg.qr(H[:,[0,2]],mode='complete')[0][:,2:].T
        B=np.zeros((len(ix),2,6*f+1))
        for l,frame in enumerate(c[ix]):
            B[l,:,6*frame:6*frame+3]=rot*tangent[l]@b.skew(direction[l])
            B[l,:,6*frame+3:6*frame+6]=-move*deriv[l]
        if s['radius']>0:
            B[:,:,-1]=-rad*np.einsum('ijk,ik->ij',deriv,C[ix]/s['radius'])
        obs=np.einsum('ijk,ik->ij',tangent,D[ix]-direction).ravel()
        h=Q@H[:,1]
        # Whiten angular noise and independent unresolved surface scatter.
        L=np.linalg.cholesky(cfg['sigma']**2*np.eye(len(h))+cfg['scatter']**2*np.outer(h,h))
        v=np.linalg.solve(L,np.column_stack([h,Q@B.reshape(len(obs),-1),Q@obs]))
        blocks.append(v)
        baselines.append(np.linalg.norm(C[ix]-C[ix[0]],axis=1).max())
    if not n:return None
    A=np.zeros((sum(map(len,blocks)),n))
    row=0
    for j,V in enumerate(blocks):
        A[row:row+len(V),j]=V[:,0];row+=len(V)
    M=np.vstack(blocks)
    return A,M[:,1:-1],M[:,-1],xyz[:,[0,2]],labels,selected,np.array(baselines)

def eliminate(A,B,y):
    # Singular values of B measure the response to one camera-prior SD.
    q,d,_=np.linalg.svd(B,full_matrices=False)
    use=d>max(d.max()*1e-9,1e-11)
    q=q[:,use];d=d[use]
    X=q.T@A;v=q.T@y
    Z=A-q@X
    exact=A.T@A;free=Z.T@Z
    f=1/(1+d*d)
    return dict(known=(exact,A.T@y),free=(free,Z.T@(y-q@v)),
        prior=(free+X.T@(f[:,None]*X),Z.T@(y-q@v)+X.T@(f*v)))

def spectrum(F,xy,part,step):
    d2=((xy[:,None]-xy[None])**2).sum(2)
    K=np.exp(-.5*d2/(2*step)**2)*(part[:,None]==part[None])
    L=np.linalg.cholesky(K+np.eye(len(F))*1e-10)
    lam=np.linalg.eigvalsh(L.T@F@L).clip(0)[::-1]
    return lam

def templates(s,cloud,sel):
    j=s['j'];r=s['radius'];Q=cloud[f'q{j}'];v=cloud[f'v{j}']
    U=beta*(v.reshape(-1,5)+opt.prior)/np.sqrt(len(Q))
    grid=cloud['grid'];step=int(cloud['step'])
    first=s['obs'][s['a'][sel]]
    idx=first[:,0].astype(int)
    D=np.einsum('ni,nkij->knj',first[:,2:5],Q[idx])
    C=r*b.unit(Q[idx,:,2].transpose(1,0,2)*[1,0,1])
    # Register fixed local offsets by candidate heading only. Preserve range.
    rho=s['rho'][sel]
    P=C+b.unit(D*[1,0,1])*np.sqrt(1/rho**2-height**2)[None,:,None]
    g=np.repeat(grid,5,0)
    a,h=np.tile(offset,(len(grid),1)).T[:,:,None]
    H=sample(g,step,a,h)
    def mean(sign):
        z=sample(g,step,a+sign*P[...,0],h+sign*P[...,2])-H
        return np.nan_to_num(z).clip(-1.6,1.6)
    return U,mean(1),mean(-1)

def geographic(F,g,H):
    # Gaussian mean-channel upper bound, uniform sites and supplied offset.
    M=len(H)//5
    gram=H@F@H.T
    score=(H@g-.5*gram.diagonal()).reshape(M,5)
    upper=[];binary=[]
    for k in range(5):
        G=gram[k::5,k::5]
        P=np.eye(M)-np.ones((M,M))/M
        eig=np.linalg.eigvalsh(P@G@P/M).clip(0)
        upper.append(min(np.log2(M),.5*np.log2(1+eig).sum()))
        dist=(G.diagonal()[:,None]+G.diagonal()[None,:]-2*G).clip(0)
        np.fill_diagonal(dist,np.inf)
        binary.extend([.5*(1+erf(np.sqrt(u/8))) for u in dist.min(1)])
    return score,float(np.average(upper,weights=np.exp(opt.prior))),float(np.average(np.array(binary).reshape(5,M).mean(1),weights=np.exp(opt.prior)))

def train_noise():
    residual=[];rough=[]
    for m in train:
        cache=np.load(f'../structure/cloud{m}.npz')
        step=int(cache['step'])
        _,query=synthetic(m,step)
        for j in range(12):
            obs,pts,C,R=simulate(m,j,query[j:j+1],step)
            c,t=obs[:,:2].astype(int).T
            true=b.unit(pts[t]-C[c])
            residual.extend(np.einsum('ijk,ik->ij',b.tangent(true).transpose(0,2,1),b.world(R,c,obs[:,2:])-true).ravel())
            dx,dz=np.load(f'../panorama/pset{m}.npz')['truth'][j,0,5:7]
            elev=sample(query[j:j+1],step,dx+pts[None,:,0],dz+pts[None,:,2])[0]
            noise=pts[:,1]-elev
            rough.extend(noise-np.median(noise))
    return dict(sigma=float(np.median(abs(np.array(residual)))/.67449),
        scatter=float(np.median(abs(np.array(rough)))/.67449),motion=motion_prior())

def fit():
    cfg=train_noise();sets=[]
    for m in cal:
        cloud=np.load(f'../structure/cloud{m}.npz')
        for s in data(m):
            A,B,y,xy,part,sel,span=design(s,cfg)
            U,H,_=templates(s,cloud,sel)
            F,g=eliminate(A,B,y)['prior']
            M=geographic(F,g,H)[0]/len(sel)
            sets.append((U,M,cloud['y'][s['j']]))
    grid=[]
    for w in [0,.001,.01,.1,1.,10.,100.]:
        z=np.stack([score(U,M,w) for U,M,_ in sets])
        grid.append([float(metrics(z,np.array([v for _,_,v in sets]))[1].mean()),w])
    cfg.update(grid=grid,weight=min(grid)[1])
    return cfg
if __name__=='__main__':
    cfg=fit();print(cfg)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
