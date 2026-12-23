"""Post-freeze synthetic alignments and heading sensitivity."""
from fit import *
rows=[]
for m in test:
    b=np.load(f'block{m}.npz')
    k=np.load(f'factorial{m}.npz')['S']
    y=b['y'];i=np.arange(len(y))
    truth=b['pos']-b['xy'][y]
    rng=np.random.default_rng(56294+m)
    rng.uniform(0,2*np.pi)
    np.testing.assert_allclose(rng.uniform(-15,15,(24,2)),truth)
    head=rng.uniform(0,360,24)
    err=abs((b['heading'][i,y]-head+180)%360-180)
    assert k.shape==(3,*b['S'].shape)
    for name,S in zip(['estimated','attitude','attitude_offset','offset'],[b['S'],*k]):
        # Same fixed marginal statistic in each arm. No skyline score added.
        q=pooled(S.astype(float),16)
        for mirror in [0,1]:
            a=q[:,:,mirror]-.5*q[:,:,1-mirror]
            rival=np.where(np.eye(12)[y]>0,-np.inf,a).max(1)
            rows.append(dict(region=m,model=name,reflected=mirror,n=len(y),correct=int(sum(a[i,y]>rival)),
                        median_margin=np.median(a[i,y]-rival),median_offset=np.median(np.linalg.norm(truth,axis=1)),
                        initial_heading_error=np.median(err)))
for name in ['estimated','attitude','attitude_offset','offset']:
    for mirror in [0,1]:
        counts=[v['correct'] for v in rows if v['model']==name and v['reflected']==mirror]
        print(name,mirror,counts,sum(counts))
with open('diagnostic.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
