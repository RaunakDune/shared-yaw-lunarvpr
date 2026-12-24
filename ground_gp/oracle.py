"""Post-freeze simulation diagnostic. Replace fitted camera geometry only."""
from trial import *
def diagnostic():
    cfg=json.load(open('config.json'))
    rows=[]
    for m in test:
        raw=dict(np.load(f'rays{m}.npz'))
        cache=np.load(f'../structure/cloud{m}.npz')
        step=int(cache['step'])
        _,query=synthetic(m,step)
        for j in range(12):
            obs,pts,C,R=simulate(m,j,query[j:j+1],step)
            v=raw[str(j)]
            _,te=base.split(obs,j)
            np.testing.assert_allclose(te,v[:,:5])
            c=te[:,0].astype(int)
            for name in ['fit','centers','rotations','both']:
                u=v.copy()
                if name in ['both','rotations']:
                    u[:,5:8]=b.world(R,c,te[:,2:])
                if name in ['both','centers']:
                    # Align known centers to the estimated gauge if keeping fitted rotations.
                    if name=='centers':
                        F,rr=b.fit(12,base.split(obs,j)[0],True,depth_sd=.02)
                        for group in np.unique(v[:,11]):
                            take=v[:,11]==group
                            idx=np.unique(c[take])
                            a,_,bt=np.linalg.svd(R[idx].reshape(-1,3).T@F[idx].reshape(-1,3))
                            u[take,8:11]=C[c[take]]@a@bt
                    else:u[:,8:11]=C[c]
                if name=='rotations':u[:,8:11]=float(cache[f'r{j}'])*b.forward(R)[c]
                s=scene(m,j,{str(j):u},cache)
                _,rho,sd,*_=solve(s,cfg,'full',False)
                q=solve(s,cfg)[0]
                e=prediction(s,q);k=s['n']>=3
                err=abs(rho-s['truth'])
                rows.append(dict(region=m,group=j,geometry=name,tracks=len(err),mae=err.mean(),
                    flat=abs(s['rho']-s['truth']).mean(),covered=sum(err<1.96*sd),
                    predicted=sum(e[k]<.015),total=sum(k)))
    save('diagnostic',rows)
    for name in ['fit','centers','rotations','both']:
        z=[r for r in rows if r['geometry']==name]
        print(name,np.mean([r['mae'] for r in z]),np.mean([r['flat'] for r in z]),
              sum(r['covered'] for r in z)/sum(r['tracks'] for r in z),sum(r['predicted'] for r in z))
if __name__=='__main__':diagnostic()
