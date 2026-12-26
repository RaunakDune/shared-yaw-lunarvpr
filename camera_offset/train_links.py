"""Link-error model for each kind of link, training blocks only. python train_links.py"""
from pipeline import *
import importlib.util
from multiprocessing import Pool
from scipy.optimize import minimize
s=importlib.util.spec_from_file_location('ml',UM/'links.py');ml=importlib.util.module_from_spec(s);s.loader.exec_module(ml)
def table(blocks,kind):
    rows=[]
    for m in blocks:
        for arm in (0,1):
            for g,r in enumerate(simulated(m,arm,kind)[1]):
                L=r['L'];rs=ml.sweep_residual(L);C=r['C']
                for q in L:
                    a,b=int(q[0]),int(q[1])
                    if b-a>2:continue
                    T=C[a].T@C[b];e=np.rad2deg(log(T.T@q[4:].reshape(3,3)));t=np.rad2deg(log(T));rows.append([m,g,0,arm,b-a,q[2],q[3],*e,np.linalg.norm(t),e@t/np.linalg.norm(t),rs])
    x=np.array(rows);F=ml.feats(x[:,5],x[:,6],x[:,4],x[:,12]);gid=np.unique(x[:,:4],axis=0,return_inverse=True)[1].ravel();return x,(F,x[:,11],(x[:,7:10]**2).sum(1),x[:,10],gid,gid.max()+1)
def score(a):
    kind,mu,tau,inf,m,arm=a;use(kind,mu=mu,tau=tau,inflate=inf);out=[]
    for r in simulated(m,arm,kind)[1]:
        w,fail,cw,cs,U=motion(dict(r,V=np.ones(6,bool)),'dense');s=0
        for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(0,5)]:
            ij=j*(j-1)//2+i;T=r['C'][r['keys'][i]].T@r['C'][r['keys'][j]];e=np.array([np.rad2deg(np.linalg.norm(log(T.T@U[k,ij]))) for k in range(len(w))]);p=np.zeros(len(w))
            for c in range(2):p+=np.where(cw[:,ij,c]>0,cw[:,ij,c]*gauss3(e*e,np.maximum(cs[:,ij,c],.1)**2),0)
            s-=np.log((w*((1-fail[:,ij])*p+fail[:,ij]*unif(e))).sum())
        out.append(s/6)
    return np.mean(out)
def fit_links(kind):
    x,args=table(TRAIN,kind);best=None
    for s in range(3):
        o=minimize(ml.nll,ml.T0+np.random.default_rng(s).normal(0,.2,13)*np.r_[np.ones(10),.05,1,1],args=args,method='L-BFGS-B')
        if best is None or o.fun<best.fun:best=o
    t=best.x;y,b=table(CAL,kind);print(kind,'links',len(x),'nll train %.3f calibration %.3f'%(best.fun/len(x),ml.nll(t,*b)/len(y)),'persistent scale %.4f sd %.4f'%(t[10],np.exp(t[11])),np.round(t,3),flush=True)
    for arm in (0,1):
        z=y[y[:,3]==arm];e=np.linalg.norm(z[:,7:10],axis=1);sg=ml.split(t,ml.feats(z[:,5],z[:,6],z[:,4],z[:,12]))[0];print('  calibration arm',arm,'error median %.3f p90 %.2f, stated sd median %.3f'%(np.median(e),np.percentile(e,90),np.median(sg)))
    return dict(theta=t.tolist(),fail=ml.FAIL,train=TRAIN)
if __name__=='__main__':
    with Pool(2) as p:R=p.map(fit_links,KINDS)
    for kind,d in zip(KINDS,R):(HERE/f'link_{kind}.json').write_text(json.dumps(d,indent=1))
    with Pool(int(os.environ.get('P','30'))) as p:
        for kind,d in zip(KINDS,R):
            mu,tau=d['theta'][10],float(np.exp(d['theta'][11]));best=None
            G=[(mu,b*tau,c) for b in (1.,1.6,2.5) for c in (1.,2.,4.,8.,16.)];J=[(kind,*g,m,arm) for g in G for m in TRAIN for arm in (0,1)];v=np.array(p.map(score,J,chunksize=1)).reshape(len(G),-1,2)
            for g,q in zip(G,v):
                if best is None or q.mean()<best[0]:best=(q.mean(),g,q.mean(0))
            print(kind,'selected mean, sd, inflation',np.round(best[1],4),'density score %.3f'%best[0],'fixed, moving',np.round(best[2],3),'range over grid %.3f to %.3f'%(v.mean((1,2)).min(),v.mean((1,2)).max()),flush=True)
            d.update(mu=best[1][0],tau=best[1][1],inflate=best[1][2]);(HERE/f'link_{kind}.json').write_text(json.dumps(d,indent=1))
