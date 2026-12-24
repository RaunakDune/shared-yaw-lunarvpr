"""Post-freeze consistency check. Does the nominal noise model explain actual observations?"""
from audit import *
def diagnostic():
    cfg=json.load(open('config.json'))
    rows=[]
    for m in test+real:
        scenes_m=data(m)
        cloud=np.load(f'../structure/cloud{m}.npz')
        for s in scenes_m:
            j=s['j'];truth=int(cloud['y'][j])
            A,B,y,xy,part,sel,span=design(s,cfg)
            U,H,_=templates(s,cloud,sel)
            # Mahalanobis residuals under the nominal camera prior.
            S=np.eye(B.shape[1])+B.T@B
            def whitened(y):
                x=np.linalg.solve(S,B.T@y)
                return (((y-B@x)**2).sum(0)+(x*x).sum(0))/len(y)
            q=whitened(y[:,None]-A@H.T).reshape(-1,5)
            typical=np.median(abs(y-A@H[5*truth]))/.67449
            F,g=eliminate(A,B,y)['prior']
            delta=H[5*truth]-H[::5]
            d2=np.einsum('ij,ij->i',delta@F,delta)
            d2[truth]=np.inf
            competitor=d2.argmin()
            h=delta[competitor]
            margin=h@(g-F@H[5*truth])/np.sqrt(max(1e-12,d2[competitor]))
            rows.append(dict(region=m,group=j,flat=np.sqrt(whitened(y)),center=np.sqrt(q[truth,0]),
                 best=np.sqrt(q[truth].min()),typical=typical,nearest=competitor,
                 separation=np.sqrt(d2[competitor]),innovation=margin))
    save('innovation',rows)
    for ms in [test,real]:
        a=[r for r in rows if r['region'] in ms]
        print(ms,[(k,round(float(np.median([abs(r[k]) for r in a])),3)) for k in ['flat','center','best','typical','separation','innovation']])
        print('within 1.96, model pair, observed pair',sum(abs(r['innovation'])<=1.96 for r in a),
              np.mean([.5*(1+erf(r['separation']/np.sqrt(8))) for r in a]),
              sum(r['innovation']+r['separation']/2>1e-8 for r in a))
if __name__=='__main__':diagnostic()
