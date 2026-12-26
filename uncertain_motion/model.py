"""Uncertain-link trajectory model: image and gyro motion posteriors, orientation lattices and station evidence."""
import numpy as np,ctypes as ct,json,sys,itertools,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parent;DATA=HERE/'data';CACHE=Path(os.environ.get('CACHE',HERE/'cache'))
sys.path[:0]=[str(REPO/'persistent'),str(REPO/'verify')]
from tracker import exp,log,integrate
from motion import rotation,angle
_L=ct.CDLL(str(HERE/'lat.so'));_L.lattice.argtypes=[ct.c_int]*5+[ct.c_double]*2+[ct.c_void_p]*4
_F=ct.CDLL(str(HERE/'filt.so'))
_F.emission.argtypes=[ct.c_int]*4+[ct.c_double]*6+[ct.c_void_p]*3
_F.filter.argtypes=[ct.c_int]*5+[ct.c_double]*2+[ct.c_int]*2+[ct.c_void_p]*9
GRID=dict(N=720,np_=7,nr=7,dp=.3,dr=.6)
TILT=np.array([-12.,9.,0.,6.])
FOCAL=256/np.tan(np.deg2rad(24.5))
LINK=json.loads((HERE/'link.json').read_text()) if (HERE/'link.json').exists() else None
def ptr(a):return a.ctypes.data
# ---------------------------------------------------------------- inputs
def rays(edge,f):
    y,w=edge.astype(float).T
    X=np.stack([18+5*np.arange(96)-255.5,255.5-y,np.full(96,f)],1);X/=np.linalg.norm(X,axis=1)[:,None]
    a=np.r_[np.zeros(4),w[4:]*w[:-4]]
    return np.ascontiguousarray(np.c_[X,w/w.sum(),a/(a.sum()+1e-9)],'d')
def simulated(m,arm,root=DATA):
    root=Path(root);bank=np.load(root/f'bank{m}.npz')['bank'];pose=np.load(root/f'pose{m}.npz')
    rows=[]
    for j in range(8):
        for l in range(pose['P'].shape[1]):
            d=np.load(root/f'obs{m}_{j}_{l}.npz');C=d['C'];E=d['edge'][arm]
            rows.append(dict(block=m,arm=arm,group=j*pose['P'].shape[1]+l,station=j,sun=round(float(d['sun'][1]),3),keys=np.arange(0,24,4),
                C=C,G=integrate(C,7711+100*m+j),L=d[f'L{arm}'],edge=E,f=np.full(6,FOCAL),V=E[:,:,1].mean(1)>=.1,P=pose['P'][j,l,arm]))
    return bank,rows
def lattice(q,bank,grid=GRID):
    S=len(bank);h=np.ascontiguousarray(bank,'d');g=grid
    pr=np.empty((S,g['N'],2),'f');o=np.empty((S,g['N'],g['np_'],g['nr']),'f')
    _L.lattice(len(q),S,g['N'],g['np_'],g['nr'],g['dp'],g['dr'],ptr(q),ptr(h),ptr(pr),ptr(o));return pr,o
def scores(bank,r,grid=GRID):
    ix=np.flatnonzero(r['V'])
    if not len(ix):return np.zeros((0,len(bank),grid['N'],2),'f'),np.zeros((0,len(bank),grid['N'],grid['np_'],grid['nr']),'f')
    a=[lattice(rays(r['edge'][i],r['f'][i]),bank,grid) for i in ix]
    return np.stack([x for x,_ in a]),np.stack([y for _,y in a])
# ---------------------------------------------------------------- motion
def sweep_residual(L):
    if not len(L):return 1.5
    a=L[(L[:,1]-L[:,0]<=2)&(L[:,1]>L[:,0])];b=a[a[:,2]>=50]
    a=b if len(b)>=3 else a
    return float(np.median(a[:,3])*1e3) if len(a) else 1.5
def edge_model(n,res,stride,rs,p=None):
    t=np.array((p or LINK)['theta']);n=np.asarray(n,float);res=np.asarray(res,float)
    g=1/(1+np.exp(-(rs-t[0])/np.exp(t[1])));u=np.log(n/20);h=np.log(np.maximum(res,2e-4)/2e-3)
    s=np.sqrt(.0025+np.exp(2*(t[2]+t[3]*u+t[4]*g+t[5]*(np.asarray(stride)==2)+t[12]*h)))
    wl=1/(1+np.exp(-(t[6]+t[7]*u+t[8]*g)));return s,(1+np.exp(t[9]))*s,wl,g
def drift():return LINK.get('mu',LINK['theta'][10]),LINK.get('tau',float(np.exp(LINK['theta'][11])))
GYRO_BIAS=.3;GYRO_STEP=.05     # deg/s prior bias SD; deg white noise per 0.25 s step (1 deg/s per 100 Hz sample)
def unif(e):
    th=np.maximum(np.deg2rad(e),1e-3);return (1-np.cos(th))/(4*np.pi**2*th**2)*(np.pi/180)**3
def gauss3(d2,v):return np.exp(-.5*d2/v)/(2*np.pi*v)**1.5
def average(nodes,ed,wt,X=None):
    # Isotropic rotation averaging, frame 0 fixed. ed: list of (i,j,R).
    if X is None:
        X={0:np.eye(3)};order=np.argsort(-wt)
        while len(X)<nodes:
            for e in order:
                i,j,R=ed[e]
                if wt[e]<=0:continue
                if i in X and j not in X:X[j]=X[i]@R;break
                if j in X and i not in X:X[i]=X[j]@R.T;break
            else:return None
        X=np.stack([X[k] for k in range(nodes)])
    for _ in range(4):
        H=np.zeros((nodes,nodes));b=np.zeros((nodes,3))
        for w,(i,j,R) in zip(wt,ed):
            if w<=0:continue
            # world-frame residual rotation taking the prediction to the measurement
            r=log(X[i]@R@X[j].T);H[i,i]+=w;H[j,j]+=w;H[i,j]-=w;H[j,i]-=w;b[j]+=w*r;b[i]-=w*r
        d=np.zeros((nodes,3));d[1:]=np.linalg.lstsq(H[1:,1:],b[1:],rcond=None)[0]
        X=np.stack([exp(a)@x for a,x in zip(d,X)])
        if np.abs(d).max()<1e-7:break
    return X
def resist(nodes,ij,w):
    # Effective variance between first and last node for a batch of edge precisions w [B,E]. inf when disconnected.
    B=len(w);H=np.zeros((B,nodes,nodes))
    for e,(i,j) in enumerate(ij):H[:,i,i]+=w[:,e];H[:,j,j]+=w[:,e];H[:,i,j]-=w[:,e];H[:,j,i]-=w[:,e]
    A=H[:,1:,1:]+1e-9*np.eye(nodes-1);v=np.linalg.inv(A)[:,-1,-1];return np.where(v>1e6,np.inf,v)
def compress(w,v,split=.36):
    # two moment-matched Gaussians, below and above 0.6 degrees
    w=np.asarray(w);v=np.asarray(v);out=[]
    for z in (v<split,v>=split):
        s=w[z].sum();out.append((s,np.sqrt((w[z]*v[z]).sum()/s) if s>0 else 1.))
    return out
def interval(a,b,L,mode,scale,G=None,bias=np.zeros(3)):
    """Relative rotation of frame b into frame a: mean, mixture of standard deviations, failure probability."""
    nodes=b-a+1;rs=sweep_residual(L);ed=[];sg=[];sl=[];wl=[];wf=[];ij=[]
    if mode!='gyro':
        for q in L:
            i,j=int(q[0]),int(q[1])
            if i<a or j>b or j-i>2 or j<=i:continue
            s,l,w,g=edge_model(q[2],q[3],j-i,rs);k_=np.sqrt(LINK.get('inflate',1.));s=s*k_;l=l*k_;R=q[4:].reshape(3,3)
            if mode!='dense0':R=exp(log(R)/(1+float(g)*scale))
            ed.append((i-a,j-a,R));ij.append((i-a,j-a));sg.append(float(s));sl.append(float(l));wl.append(float(w));wf.append(LINK['fail'])
    if mode in ('fusion','gyro'):
        for k in range(a,b):
            M=G[k].T@G[k+1]@exp(-np.deg2rad(bias)*.25)
            ed.append((k-a,k-a+1,M));ij.append((k-a,k-a+1));sg.append(GYRO_STEP);sl.append(GYRO_STEP);wl.append(0.);wf.append(0.)
    if not ed:return np.eye(3),[(0.,1.),(0.,1.)],1.
    sg,sl,wl,wf=map(np.array,(sg,sl,wl,wf));E=len(ed)
    rho=np.stack([(1-wf)*(1-wl),(1-wf)*wl,wf],1);prior=rho.copy()
    for it in range(3):
        wt=rho[:,0]/sg**2+rho[:,1]/sl**2
        new=prior.copy();okay=False
        if E>=nodes:            # some redundancy: compare each edge with the rest of the graph
            for e in range(E):
                if wf[e]==0:continue
                w2=wt.copy();w2[e]=0
                i,j=ij[e]
                if i==j:continue
                sub=average(nodes,ed,w2)
                if sub is None:continue
                H=np.zeros((nodes,nodes))
                for w,(x,y) in zip(w2,ij):H[x,x]+=w;H[y,y]+=w;H[x,y]-=w;H[y,x]-=w
                Q=np.linalg.pinv(H);v=Q[i,i]+Q[j,j]-2*Q[i,j]
                d=np.rad2deg(np.linalg.norm(log(sub[i]@ed[e][2]@sub[j].T)))
                p=np.array([prior[e,0]*gauss3(d*d,sg[e]**2+v),prior[e,1]*gauss3(d*d,sl[e]**2+v),prior[e,2]*unif(d)])+1e-300
                new[e]=p/p.sum();okay=True
        rho=new
        if not okay:break
    wt=rho[:,0]/sg**2+rho[:,1]/sl**2
    X=average(nodes,ed,wt)
    if X is None:return np.eye(3),[(0.,1.),(0.,1.)],1.
    U=X[0].T@X[-1]
    # Distribution of the effective variance over edge states
    var=[i for i in range(E) if wf[i]>0]
    if not var:st=np.zeros((1,0),int);pw=np.ones(1)
    elif len(var)<=7:st=np.array(list(itertools.product(range(3),repeat=len(var))));pw=np.prod(rho[var,st],1)
    else:
        u=np.random.default_rng(5).random((4000,len(var)));st=(u>rho[var,0]).astype(int)+(u>rho[var,0]+rho[var,1]);pw=np.full(4000,1/4000)
    prec=np.stack([1/sg**2,1/sl**2,0*sg],1);w=np.tile(prec[:,0],(len(st),1))
    for c,e in enumerate(var):w[:,e]=prec[e,st[:,c]]
    v=resist(nodes,ij,w);bad=~np.isfinite(v);fail=float(pw[bad].sum())
    good=pw[~bad]/max(pw[~bad].sum(),1e-300)
    return U,compress(good,v[~bad]),min(fail,1.)
def bias_posterior(r):
    # Robust linear regression of image-minus-gyro residuals on a constant body-rate bias and the persistent image scale.
    last=int(r['keys'][-1]);rs=sweep_residual(r['L']);A=[];y=[];P=[]
    for q in r['L']:
        i,j=int(q[0]),int(q[1])
        if j>last or j-i>2 or j<=i:continue
        s,l,w,g=edge_model(q[2],q[3],j-i,rs);k_=np.sqrt(LINK.get('inflate',1.));s=s*k_;l=l*k_;V=q[4:].reshape(3,3);M=r['G'][i].T@r['G'][j]
        J=sum((r['G'][k+1].T@r['G'][j]).T*.25 for k in range(i,j))
        A.append(np.c_[-J,np.rad2deg(log(V))*g]);y.append(np.rad2deg(log(M.T@V)));P.append([s,l,w,(j-i)*GYRO_STEP**2])
    mu,tau=drift();Li=np.diag(1/np.array([GYRO_BIAS]*3+[tau])**2);m0=np.array([0,0,0,mu]);b=m0.copy()
    if not y:return b,np.linalg.inv(Li)
    A=np.array(A);y=np.array(y);P=np.array(P);f=LINK['fail']
    for it in range(12):
        d2=((y-A@b)**2).sum(1)
        c=np.stack([(1-f)*(1-P[:,2])*gauss3(d2,P[:,0]**2+P[:,3]),(1-f)*P[:,2]*gauss3(d2,P[:,1]**2+P[:,3]),f*unif(np.sqrt(d2))],1)
        c/=c.sum(1,keepdims=True)
        w=c[:,0]/(P[:,0]**2+P[:,3])+c[:,1]/(P[:,1]**2+P[:,3])
        H=Li+np.einsum('e,eki,ekj->ij',w,A,A);b=np.linalg.solve(H,Li@m0+np.einsum('e,eki,ek->i',w,A,y))
    return b,np.linalg.inv(H)
def motion(r,mode,nodes=5,persistent=True,outliers=True):
    """Pairwise link mixtures for the usable views. Returns weights [K], fail [K,PN], cw/cs [K,PN,2], U [K,PN,3,3]."""
    ids=np.flatnonzero(r['V']);keys=r['keys'];n=len(ids);PN=n*(n-1)//2
    if mode in ('single','perfect') or n<2:nodes=1
    x,w=np.polynomial.hermite_e.hermegauss(nodes);w=w/w.sum()
    if not persistent:x=np.zeros(1);w=np.ones(1)
    K=len(w);fail=np.ones((K,PN));cw=np.zeros((K,PN,2));cs=np.ones((K,PN,2));U=np.tile(np.eye(3),(K,PN,1,1))
    if mode=='single' or n<2:return w,fail,cw,cs,U
    mu,tau=drift();extra=np.zeros(len(keys)-1)
    if mode in ('fusion','gyro'):b,S=bias_posterior(r) if mode=='fusion' else (np.array([0,0,0,mu]),np.diag(np.r_[[GYRO_BIAS**2]*3,tau**2]))
    for k in range(K):
        seg=[]
        for a,c in zip(keys[:-1],keys[1:]):
            a,c=int(a),int(c)
            if mode=='perfect':seg.append((r['C'][a].T@r['C'][c],[(1.,1e-3),(0.,1.)],0.));continue
            if mode in ('fusion','gyro'):
                # heading-axis bias is a persistent state; the other two enter as independent link variance
                bb=b[:3]+np.array([0,x[k]*np.sqrt(S[1,1]),0]);u,m,f=interval(a,c,r['L'],mode,b[3],r['G'],bb)
                v=(S[0,0]+S[2,2])/2*((c-a)*.25)**2
                if not persistent:v=v+S[1,1]*((c-a)*.25)**2
            else:
                u,m,f=interval(a,c,r['L'],mode,mu+(x[k]*tau if persistent else 0));v=0.
                if not persistent:v=(tau*15*(c-a))**2/3
            m=[(p,np.sqrt(s*s+v)) for p,s in m]
            if not outliers:    # every connected link treated as good
                p=m[0][0]>0;m=[(1.,m[0][1] if p else m[1][1]),(0.,1.)];f=0. if f<1 else 1.
            seg.append((u,m,f))
        for j in range(1,n):
            for i in range(j):
                R=np.eye(3);W_=[1.];Vv=[0.];ok=1.
                for u,m,f in seg[ids[i]:ids[j]]:
                    R=R@u;ok*=1-f;W_,Vv=zip(*[(p*q,v+s*s) for p,v in zip(W_,Vv) for q,s in m if q>0]) if ok>0 else ([0.],[1.])
                    if len(W_)>8:W_,Vv=zip(*[(p,s*s) for p,s in compress(W_,Vv)])
                ij=j*(j-1)//2+i;U[k,ij]=R;fail[k,ij]=1-ok
                for c,(p,s) in enumerate(compress(W_,Vv)):cw[k,ij,c]=p;cs[k,ij,c]=s
    return w,fail,cw,cs,U
# ---------------------------------------------------------------- station evidence
def emission(pr,f,b,slack,grid=GRID):
    E=np.empty_like(f);g=grid
    for v in range(len(f)):_F.emission(f.shape[1],g['N'],g['np_'],g['nr'],g['dp'],g['dr'],b,slack[0],slack[1],slack[2],ptr(pr[v]),ptr(f[v]),ptr(E[v]))
    return E
def evidence(pr,E,phi,links,grid=GRID):
    V=len(E)
    if V==0:return np.zeros(E.shape[1])
    w,fail,cw,cs,U=links;K=len(w);S=E.shape[1];g=grid;out=np.empty((K,S))
    phi=np.full(V,float(phi));arr=[np.ascontiguousarray(a,'d') for a in (fail,cw,cs,U.reshape(K,-1,9),TILT)]
    _F.filter(V,S,g['N'],g['np_'],g['nr'],g['dp'],g['dr'],K,2,ptr(pr),ptr(E),ptr(phi),*[ptr(a) for a in arr],ptr(out))
    m=out.max(0);return m+np.log(np.einsum('k,ks->s',w,np.exp(out-m)))
def nats(z,t):
    p=z-z.max();p=p-np.log(np.exp(p).sum());return -p[t]/np.log(2)
