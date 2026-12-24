"""Post-freeze diagnostic of relative pose in simulated camera components."""
from audit_joint import *
def diagnostic():
    rows=[]
    cfg=json.load(open('config.json'))
    for m in test:
        cache=np.load(f'../structure/cloud{m}.npz')
        step=int(cache['step'])
        _,query=synthetic(m,step)
        for s in data(m):
            j=s['j']
            obs,pts,C,R=simulate(m,j,query[j:j+1],step)
            tr,_=base.split(obs,j)
            F,r=b.fit(len(R),tr,True,depth_sd=.02)
            parts=base.components(len(R),tr)[1]
            for mode in ['fixed','joint','rotation','translation']:
                model=Problem(s,cfg,False,mode)
                z=model.solve();w=np.zeros((len(R),3));delta=w.copy()
                w[:model.f]=model.geometry(z)[2]
                delta[:model.f]=model.move*z[model.n:-1].reshape(-1,6)[:,3:]
                U=F@b.exp(w).transpose(0,2,1)
                P=(r+model.rad*z[-1])*b.forward(F)+delta
                for part in parts:
                    for i,k in zip(part,part[1:]):
                        if k-i!=1:continue
                        a=U[i]@U[k].T
                        t=R[i]@R[k].T
                        angle=np.rad2deg(np.arccos(((np.trace(a.T@t)-1)/2).clip(-1,1)))
                        move=np.linalg.norm((P[k]-P[i])@U[i].T-(C[k]-C[i])@R[i].T)
                        rows.append(dict(region=m,group=j,first=i,mode=mode,deg=angle,meters=move))
    save('pose_check',rows)
    for k in ['fixed','joint','rotation','translation']:
        vals=np.array([[r['deg'],r['meters']] for r in rows if r['mode']==k])
        print(k,len(vals),np.median(vals,0),np.mean(vals,0))
    pred=read('predictions')
    for k in ['joint','search','bundle_joint','bundle_search']:
        def picks(arm):return [r['pred'] for r in pred if int(r['region']) in real and r['method']==arm]
        print(k,sum(a!=b for a,b in zip(picks(k),picks('bundle' if 'bundle' in k else 'pivot'))))
    for ms in [test,real]:
        print(ms,np.percentile([[float(r[k]) for k in ['angle_deg','center_m']] for r in read('motion') if int(r['region']) in ms],[50,90],axis=0))
if __name__=='__main__':diagnostic()
