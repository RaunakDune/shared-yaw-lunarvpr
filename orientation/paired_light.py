"""Post-hoc common-frame comparison and confidence checks for polar sweeps."""
from study import *
cfg=json.load(open('config.json'))
rows=[]
for m in polar:
    d=np.load(f'feature{m}.npz')
    v=d['valid'].reshape(3,144).all(0)
    good=np.tile(v,3)
    groups=np.arange(432).reshape(-1,12)
    z={'sky':cfg['sky']*pool(d['P'][...,0].astype(float)*good[:,None],groups)}
    X=pool(d['X'].astype(float)*good[:,None,None,None],groups)
    for k,ids in arms.items():
        c=cfg[k]
        z[k]=z['sky']+c['gain']*project(X,ids,c['weights'])
    y=np.arange(36)%12
    for k,a in z.items():
        for i,j in enumerate(y):
            rows.append(dict(region=m,station=j,elevation=1+2*(i//12),method=k,usable=good[groups[i]].sum(),
                 hit=int((a[i]>=a[i,j]).sum()==1),bits=bits(a,y)[i]))
save('matched_frames',rows)
for k in z:
    print(k,[sum(r['hit'] for r in rows if r['method']==k and r['elevation']==e) for e in (1,3,5)])
print('matched frames',sum(r['usable'] for r in rows if r['method']=='sky' and r['elevation']==1))
print('no frames',sum(r['usable']==0 for r in rows if r['method']=='sky' and r['elevation']==1))
