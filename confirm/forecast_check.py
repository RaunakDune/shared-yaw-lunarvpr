"""Post-freeze prediction test. Every arm sees frames 0 and 1 only."""
from evaluate import *
def check():
    c=json.load(open('config.json'))
    out=[]
    for region,blocks in sets.items():
        for b in blocks:
            for i,((x,q,v,t,e),yaw,sun) in enumerate(load(b)):
                n=len(v)
                start=[old.view((x[j],q[j],v[j]),cfg,'mix') for j in [0,1]]
                history=[(j,v[j],yaw[j],start[j][1]) for j in [0,1]]
                p=soft(gain*(start[0][0]+start[1][0])/np.sqrt(2))
                left,H,_=old.predictors(n,[0,1],np.array([a[1] for a in start]))
                predictions={'history':(H@cfg['forecast'])[:,0].clip(.05,.99)}
                for method in ['terrain','dark','opposite']:
                    f=field(b,sun[0]+180*(method=='opposite'),sun[1])
                    ids,_,pred,_=forecast(n,history,f,int(b[1:])<15)
                    assert np.array_equal(ids,left)
                    predictions[method]=predict(pred,c,method)@p
                # Compare against a location-constant forecast for this sweep.
                predictions['mean']=np.full(len(left),predictions['terrain'].mean())
                y=v[left].astype(float)
                for method,a in predictions.items():
                    top=np.isclose(a,a.max(),atol=1e-10,rtol=0)
                    out.append(dict(area=region,block=b,group=i,station=t,method=method,n=len(y),
                        brier=((a-y)**2).mean(),predicted=a.mean(),usable=y.mean(),
                        best=y[top].mean(),lift=y[top].mean()-y.mean()))
    save('forecast_check',out)
    summary=[]
    rng=np.random.default_rng(917)
    for region,blocks in sets.items():
        for method in ['terrain','dark','opposite','mean','history']:
            values=[];draws=[]
            for b in blocks:
                def arm(k):return [r for r in out if r['block']==b and r['method']==k]
                a=arm(method);values+=a
                ids=np.array([r['station'] for r in a])
                z=np.array([[r['brier']-s['brier'],r['lift'],1] for r,s in zip(a,arm('terrain'))])
                unit=np.stack([z[ids==j].sum(0) for j in np.unique(ids)])
                draws.append(unit[rng.integers(len(unit),size=(20000,len(unit)))].sum(1))
            boot=np.sum(draws,axis=0)
            lo,hi=np.percentile(boot[:,:2]/boot[:,2:],[2.5,97.5],axis=0)
            summary.append(dict(area=region,method=method,**{k:np.mean([r[k] for r in values]) for k in
                ['brier','predicted','usable','best','lift']},delta_lo=lo[0],delta_hi=hi[0],lift_lo=lo[1],lift_hi=hi[1]))
    save('forecast_summary',summary)
if __name__=='__main__':check()
