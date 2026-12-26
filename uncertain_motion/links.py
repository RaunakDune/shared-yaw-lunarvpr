"""Maximum likelihood link-error model. Error vectors in degrees, components along and across the rotation axis.
g = logistic((q - c)/w) with q the sweep's median residual flags a camera that does more than rotate.
sigma^2 = 0.05^2 + exp(2(a0 + a1 log(n/20) + a2 g + a3 [stride 2] + a4 log(res/2e-3)));
persistent relative scale g*(mu + tau*eta) times the measured angle, eta ~ N(0,1) shared by a sweep; loose component: r*sigma with logit weight
b0 + b1 log(n/20) + b2 g; failure: uniform on SO(3) with declared probability."""
import numpy as np,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;DATA=HERE/'data'
sys.path[:0]=[str(HERE.parent/'persistent'),str(HERE.parent/'verify')]
from tracker import log
TRAIN=[101,102,103,104,105,106,107,108]
def sweep_residual(L):
    # Image-only flag of a translating camera: median match residual (1e-3) of the well supported links of the sweep.
    if not len(L):return 1.5
    a=L[(L[:,1]-L[:,0]<=2)&(L[:,1]>L[:,0])];b=a[a[:,2]>=50]
    a=b if len(b)>=3 else a
    return float(np.median(a[:,3])*1e3) if len(a) else 1.5
def load(blocks,root=DATA):
    rows=[]
    for m in blocks:
        for f in sorted(root.glob(f'obs{m}_*.npz')):
            d=np.load(f);C=d['C'];_,j,l=f.stem[3:].split('_')
            for k in [0,1]:
                L=d[f'L{k}'];rs=sweep_residual(L)
                for q in L:
                    a,b=int(q[0]),int(q[1])
                    if b-a>2:continue
                    V=q[4:].reshape(3,3);T=C[a].T@C[b];e=np.rad2deg(log(T.T@V));t=np.rad2deg(log(T))
                    rows.append([m,int(j),int(l),k,b-a,q[2],q[3],*e,np.linalg.norm(t),e@t/np.linalg.norm(t),rs])
    return np.array(rows)
from scipy.optimize import minimize
GH=np.polynomial.hermite_e.hermegauss(9);NODE=GH[0];WT=GH[1]/GH[1].sum()
FAIL=.01
def feats(n,res,st,rs):return np.stack([np.log(n/20),rs,(st==2)*1.,np.log(np.maximum(res,2e-4)/2e-3)],1)
def split(t,F):
    g=1/(1+np.exp(-(F[:,1]-t[0])/np.exp(t[1])))
    s=np.sqrt(.0025+np.exp(2*(t[2]+t[3]*F[:,0]+t[4]*g+t[5]*F[:,2]+t[12]*F[:,3])))
    wl=1/(1+np.exp(-(t[6]+t[7]*F[:,0]+t[8]*g)))
    return s,1+np.exp(t[9]),wl,g,t[10],np.exp(t[11])
def unif(e):
    th=np.maximum(np.deg2rad(e),1e-3);return (1-np.cos(th))/(4*np.pi**2*th**2)*(np.pi/180)**3
def nll(t,F,ax,sq,th,gid,ng):
    s,r,wl,q,mu,tau=split(t,F);cross=sq-ax**2
    lg=np.zeros((ng,len(NODE)))
    for k,eta in enumerate(NODE):
        d=(ax-th*q*(mu+tau*eta))**2+cross
        g=(1-wl)*np.exp(-.5*d/s**2)/((2*np.pi)**1.5*s**3)+wl*np.exp(-.5*d/(r*s)**2)/((2*np.pi)**1.5*(r*s)**3)
        np.add.at(lg[:,k],gid,np.log((1-FAIL)*g+FAIL*unif(np.sqrt(sq))+1e-300))
    m=lg.max(1);return -np.sum(m+np.log(np.exp(lg-m[:,None])@WT))+.05*np.sum((t-T0)**2)
T0=np.array([1.5,-1.5,-2,-.5,1.5,.3,-2,-.5,.5,.5,.02,-4.5,.5])
if __name__=='__main__':
    def prep(blocks):
        x=load(blocks);n,res,st=x[:,5],x[:,6],x[:,4];gid=np.unique(x[:,[0,1,2,3]],axis=0,return_inverse=True)[1].ravel()
        return x,feats(n,res,st,x[:,12]),n,x[:,11],(x[:,7:10]**2).sum(1),x[:,10],gid,gid.max()+1
    x,F,n,ax,sq,th,gid,ng=prep(TRAIN);best=None
    for s in range(2):
        o=minimize(nll,T0+np.random.default_rng(s).normal(0,.15,13)*np.r_[np.ones(10),.05,1,1],args=(F,ax,sq,th,gid,ng),method='L-BFGS-B')
        if best is None or o.fun<best.fun:best=o
        print(s,round(o.fun,2),np.round(o.x,3),flush=True)
    t=best.x;s,r,wl,q,mu,tau=split(t,F)
    print('loose ratio %.2f mu %.4f tau %.4f'%(r,mu,tau))
    for k in [0,1]:
        for lo,hi in [(4,7),(7,20),(20,100),(100,9999)]:
            z=(x[:,3]==k)&(n>=lo)&(n<hi);print('arm',k,lo,hi,z.sum(),'gate %.2f sigma med %.3f  empirical (median based) %.3f  ratio %.2f loose %.2f'%(q[z].mean(),np.median(s[z]),np.sqrt(np.median(sq[z])/2.366),np.sqrt(np.median(sq[z]/s[z]**2)/2.366),wl[z].mean()))
    xc,Fc,nc,axc,sqc,thc,gc,ngc=prep([b for b in [121,122,123,124] if (DATA/f'pose{b}.npz').exists()])
    print('per-link nll train %.3f held-out calibration blocks %.3f'%(best.fun/len(n),nll(t,Fc,axc,sqc,thc,gc,ngc)/len(nc)))
    json.dump(dict(theta=t.tolist(),fail=FAIL,train=TRAIN),open(HERE/'link.json','w'),indent=1)
