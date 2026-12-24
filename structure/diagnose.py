"""Post-freeze Apollo controls. No changes to scores or calibration."""
from audit import *
def run():
    points=[];rows=[]
    frozen=dict(np.load('landmarks.npz'))
    for m in real:
        data,archive=masked(m)
        for j,ids in enumerate(data[0]):
            tr,te=base.split(archive[f'arr_{j}'],j)
            if not len(te) or not len(tr):continue
            R,r=b.fit(len(ids),tr,True,depth_sd=.02)
            X=frozen[f'm{m}_{j}']
            c,t=te[:,:2].astype(int).T
            C=r*b.forward(R)
            d=b.world(R,c,te[:,2:])
            n=np.bincount(t)
            start=np.cumsum(n)-n
            end=start+n-1
            q=sigmoid(features(X)@np.array(json.load(open('config.json'))['model']))
            use=valid(X)&(n>=3)&(X[:,9]<.015)
            xyz=C[c[start]]+X[:,4:5]*d[start]
            for i in np.where(use)[0]:
                points.append(dict(region=m,group=j,track=i,first_frame=ids[c[start[i]]],views=n[i],
                                   x=xyz[i,0],up=xyz[i,1],z=xyz[i,2],confidence=q[i]))
            for i in np.where((n>=3)&(X[:,11]>0))[0]:
                a=start[i];z=end[i]
                inf=b.unit(d[a:z].mean(0))
                flat=b.unit(d[a]+max(0,-d[a,1]/1.6)*(C[c[a]]-C[c[z]]))
                np.testing.assert_allclose(np.linalg.norm(d[a]-d[z]),X[i,10],atol=1e-6)
                rows.append(dict(region=m,group=j,track=i,tri=X[i,9],first=X[i,10],
                                 mean=np.linalg.norm(inf-d[z]),flat=np.linalg.norm(flat-d[z])))
    save('local_points',points);save('controls',rows)
    for ms in [[15],[16],[17],real]:
        a=[r for r in rows if r['region'] in ms]
        print(ms,len(a),{k:sum(r[k]<.015 for r in a) for k in ['first','mean','flat','tri']})
    for k in ['first','mean','flat']:
        diff=[]
        for m in real:
            for j in sorted(set(r['group'] for r in rows if r['region']==m)):
                diff.append(np.mean([int(r['tri']<.015)-int(r[k]<.015) for r in rows if r['region']==m and r['group']==j]))
        print(k,len(diff),np.mean(diff),sum(np.array(diff)>0),sum(np.array(diff)<0))
if __name__=='__main__':run()
