"""Second stage of the link model: persistent drift and variance inflation by predictive density of keyframe-interval and sweep rotations.
Training blocks only. Correlated edges make the per-link likelihood overconfident once links are chained."""
from model import *
import model
from multiprocessing import Pool
TRAIN=[101,102,103,104,105,106,107,108]
def score(a):
    (mu,tau,inf),m,arm=a;model.LINK.update(mu=mu,tau=tau,inflate=inf);_,rows=simulated(m,arm);out=[]
    for r in rows:
        r=dict(r,V=np.ones(6,bool))
        for mode in ['dense','fusion']:
            w,fail,cw,cs,U=motion(r,mode);s=0
            for (i,j) in [(0,1),(1,2),(2,3),(3,4),(4,5),(0,5)]:
                ij=j*(j-1)//2+i;T=r['C'][r['keys'][i]].T@r['C'][r['keys'][j]]
                e=np.array([np.rad2deg(np.linalg.norm(log(T.T@U[k,ij]))) for k in range(len(w))]);p=np.zeros(len(w))
                for c in range(2):p+=np.where(cw[:,ij,c]>0,cw[:,ij,c]*gauss3(e*e,np.maximum(cs[:,ij,c],.1)**2),0)
                s-=np.log((w*((1-fail[:,ij])*p+fail[:,ij]*unif(e))).sum())
            out.append((arm,mode=='fusion',s/6))
    return out
if __name__=='__main__':
    # First pass mu .012,.018,.024 x tau .006,.012,.02 x inflation 1,2,4 chose (.012,.02,2), on the edge of tau. This is the second pass.
    grid=[(mu,tau,inf) for mu in [.008,.012] for tau in [.02,.03,.045] for inf in [1.4,2.,2.8]]
    with Pool(30) as p:res=p.map(score,[(g,m,k) for g in grid for m in TRAIN for k in (0,1)],chunksize=1)
    n=len(TRAIN)*2;best=None
    for q,g in enumerate(grid):
        x=np.array([v for b in res[q*n:(q+1)*n] for v in b]);c=[x[(x[:,0]==a)&(x[:,1]==f),2].mean() for a in (0,1) for f in (0,1)];t=float(np.mean(c))
        print(g,'arm0 dense/fusion %.3f %.3f arm1 %.3f %.3f | mean %.4f'%(*c,t))
        if best is None or t<best[0]:best=(t,g)
    print('selected',best);d=json.loads((HERE/'link.json').read_text());d.update(mu=best[1][0],tau=best[1][1],inflate=best[1][2]);(HERE/'link.json').write_text(json.dumps(d,indent=1))
