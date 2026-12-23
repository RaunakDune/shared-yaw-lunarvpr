"""Post-freeze diagnostic. Is the score informative without the original station prior?"""
from counter import *
verify()
result=[]
for tag,ms in [('simulation',test),('apollo',[15,16,17])]:
    rows=list(csv.DictReader(open(tag+'_pairs.csv')))
    store=np.load(tag+'.npz')
    for m in ms:
        d=read(m);U=d['U'];y=d['y']
        for i,t in enumerate(y):
            r=[x for x in rows if int(x['region'])==m and int(x['group'])==i and int(x['strongest'])]
            assert len(r)==4
            j=int(r[0]['rival'])
            assert j!=t
            margin=lambda k:store[k+str(m)][i,t]-store[k+str(m)][i,j]
            odds=np.array([float(x['llr']) for x in r])
            delta=np.array([float(x['gain']) for x in r])
            # Under a role-blind logit field z_ij = -z_ji the observed sign
            # has the same predicted probability under either identity.
            result.append(dict(tag=tag,region=m,group=i,station=t,rival=j,km=r[0]['km'],
                hit=int(U[i].argmax()==t),raw_gain=delta.mean(),mean_ratio=odds.mean(),
                old_margin=margin('baseline'),new_margin=margin('counter'),
                margin_change=margin('counter')-margin('baseline')))
    for flag in [0,1,None]:
        part=[r for r in result if r['tag']==tag and (flag is None or r['hit']==flag)]
        print(tag,flag,len(part),*[sum(r[k]>0 for r in part) for k in ['raw_gain','mean_ratio','margin_change']])
save('rivals',result)
