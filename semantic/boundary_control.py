"""Exploratory control after seeing the boundary ablation. No refitting."""
from study_sun import *
verify()
cfg=json.load(open('config.json'))
for index,name in enumerate(['grid','raw','shift']):
    rows=[]
    for m in (15,16,17):
        _,x,y=data(m)
        z=predict(x,cfg)
        reflected=np.clip(x[index,:, :,1,:]/np.array(cfg['scale']),-5,5)@cfg['models']['boundary']
        a={k:score(z[k][index],y) for k in ('sky','boundary','unoriented')}
        a['reflected']=score(reflected,y)
        print(name,m,'boundary, reflected hits',int(a['boundary'][:,0].sum()),int(a['reflected'][:,0].sum()))
        a['full']=a['boundary']
        rows.append((a,y))
    show(name,{k:np.concatenate([a[k] for a,y in rows]) for k in ('sky','boundary','reflected','unoriented')})
    for k in ('sky','reflected','unoriented'):paired(rows,k)
