"""True position versus four alternatives at a given distance and attitude."""
from experiment import *
files=[np.load(f'spacing{m}.npz') for m in [1,3,5,7]]
S=np.concatenate([f['S'] for f in files])
x=np.concatenate([f['offset'] for f in files])
grid=files[0]['grid']
np.testing.assert_allclose(np.linalg.norm(x[:,1:]-x[:,:1],axis=-1),
                           np.tile(np.repeat(grid,4),(len(x),1)))
cfg=json.load(open('config.json'))['hard']
rows=[]
for name,A in [('marginal',pooled(S,cfg['b'])),('maximum',pooled(S,'max')),
               ('reflected',pooled(S[...,::-1],cfg['b']))]:
    z=contrast(A,cfg['c'])
    assert np.isfinite(z).all()
    for i,r in enumerate(grid):
        delta=z[:,:1]-z[:,1+4*i:5+4*i]
        row=dict(method=name,distance_m=r,n=len(z),wins=int((delta.min(1)>0).sum()),
                 pairs_won=int((delta>0).sum()),median_margin=np.median(delta.min(1)))
        rows.append(row)
        print(row)
with open('spacing.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
