"""Post hoc diagnosis. Reveal the true station only to the forecast mixture."""
from design import *

def run_check():
    verify()
    c=json.load(open('config.json'))['full']
    rows=[]
    for m in test+apollo:
        groups,y,H,P,B=load(m)
        G=geometry(H)
        for j,(idx,s) in enumerate(zip(groups,y)):
            A,D=P[idx],B[idx]
            pool=list(range(2,len(A)))
            p,z,mu,x=forecast_scores(A,D,G,[0,1],pool,c)
            true=evidence(A[pool],D[pool])
            loss=-np.log2(soft((z+true)/np.sqrt(3))[:,s])
            for mode,prior in [('posterior',p),('revealed',np.eye(len(p))[s])]:
                f=risks(prior,z,x,[(i,) for i in range(len(pool))],2)[:,0]
                corr=np.corrcoef(f,loss)[0,1] if min(f.std(),loss.std())>1e-12 else 0.
                rows.append(dict(region=m,group=j,mode=mode,corr=corr,predicted=f.mean(),
                    pick=loss[f.argmin()],gain=loss.mean()-loss[f.argmin()]))
    save('revealed',rows)
    for regions in [test,apollo]:
        for mode in ['posterior','revealed']:
            d=[list(r.values())[3:] for r in rows if r['region'] in regions and r['mode']==mode]
            print(regions,mode,np.mean(d,0))

if __name__=='__main__':run_check()
