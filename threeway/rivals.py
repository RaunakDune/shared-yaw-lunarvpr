"""Post-evaluation check of reliability at correct and rival station hypotheses."""
from select_cv import *
verify()
c=json.load(open('config.json'))['reliability']
out=[]
for group,ms in [('simulation',test),('apollo',[15,16,17])]:
    results=[]
    for m in ms:
        d=load(m)
        y=d['y'];i=np.arange(len(y))
        p,g,z=inputs(d,c)
        U=d['U']
        alt=np.where(np.eye(U.shape[1])[y]>0,-np.inf,U).argmax(1)
        diff=d['pred'][...,1]-d['pred'][...,0]
        results.append(np.stack([v[i,t] for v in (g,p,diff,diff*g) for t in (y,alt)]))
    data=np.concatenate(results,1)
    for j,name in enumerate(['accepted','reliability','gain','gated_gain']):
        a,b=data[2*j:2*j+2]
        out.append(dict(dataset=group,measure=name,correct=a.mean(),rival=b.mean(),
                    advantage=(a-b).mean(),queries=len(a),true_higher=sum(a.mean(1)>b.mean(1))))
with open('rivals.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    w.writeheader();w.writerows(out)

# Require both candidates to pass in the same fold. Fixed multiplier and denominator.
# Map pair corrections to station scores using the previous posterior projection.
rows=[]
for tag,ms in [('simulation',test),('apollo',[15,16,17])]:
    for m in ms:
        d=load(m)
        p,g,z=inputs(d,c)
        u=d['U']
        delta=d['pred'][...,1]-d['pred'][...,0]
        common=g[:,:,None,:]&g[:,None,:,:]
        pair=((delta[:,:,None,:]-delta[:,None,:,:])*common).mean(-1)
        np.testing.assert_allclose(pair+pair.transpose(0,2,1),0,atol=1e-10)
        correction=(np.exp(logp(u))[:,None,:]*pair).sum(-1)
        w=json.load(open('config.json'))['coeff']['selective']['w']
        for j,(l,t) in enumerate(zip(logp(u+w*correction),d['y'])):
            rival=np.where(np.arange(len(l))==t,-np.inf,u[j]).argmax()
            rows.append(dict(dataset=tag,region=m,group=j,station=t,baseline=u[j].argmax(),
                             choice=l.argmax(),correct=int(l.argmax()==t),loss=-l[t],brier=1-2*np.exp(l[t])+np.exp(2*l).sum(),
                             rival=rival,common=int(common[j,t,rival].sum())))
    part=[r for r in rows if r['dataset']==tag]
    print(tag,len(part),sum(r['correct'] for r in part),sum(r['common']>0 for r in part),
          np.mean([r['loss'] for r in part]),sum(r['baseline']!=r['choice'] for r in part))
with open('common.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
