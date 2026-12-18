"""Post-freeze consistency and scale diagnostics. No model selection."""
import numpy as np
import json
from study_surface import verify,names

verify()
cfg=json.load(open('config.json'))
for run in ['simulation','apollo']:
    d=np.genfromtxt(run+'.csv',delimiter=',',names=True)
    if run=='apollo':
        old=np.genfromtxt('../pivot_ba/apollo.csv',delimiter=',',names=True)
        for a,b in [('region','region'),('group','group'),('station','station'),('pivot','full'),('zero','zero')]:
            assert np.array_equal(d[a],old[b])
    else:
        print('depth improvements',sum(d['full_rel']<d['flat_rel']),
              'median paired change',np.median(d['full_rel']-d['flat_rel']))
    print(run,'landmark total',sum(d['landmarks']),'sweep min',min(d['landmarks']))
    for m in np.unique(d['region']).astype(int):
        a=d[d['region']==m]
        x=np.load(f'pred{m}.npz')
        for key in names:
            logits=x[key]*cfg['beta'][key]
            assert np.isfinite(logits).all()
            best=logits.max(1)
            assert np.array_equal(a[key],np.where((logits==best[:,None]).sum(1)==1,logits.argmax(1),-1))
            assert np.allclose(np.exp(best-np.logaddexp.reduce(logits,axis=1)),a[key+'_confidence'])
        distances=[]
        for j,row in enumerate(a):
            z=x[f'full_ranges{j}'][:,1]
            assert len(z)==row['landmarks']
            distances.extend(z)
            R=x[f'full_R{j}']
            assert np.allclose(R@R.transpose(0,2,1),np.eye(3)) and np.allclose(np.linalg.det(R),1)
        print(m,'tracks',len(distances),'median range',round(np.median(distances),2),
              'hits at cap',sum(np.array(distances)>=159.99),'changed predictions vs pivot, flat',
              sum(a['full']!=a['pivot']),sum(a['full']!=a['flat']))
    print('changed station predictions vs pivot')
    for a in d[d['full']!=d['pivot']]:
        print([int(a[k]) for k in ['region','group','station','pivot','full','flat','reverse']])

# Exploratory check using existing simulation temperatures, with no refit.
from surface import e
for key in ['pivot','full']:
    for scale in ['pivot','full']:
        scores=[]
        for m in [15,16,17]:
            z=np.load(f'pred{m}.npz')[key]
            y=d['station'][d['region']==m].astype(int)
            scores.extend(e.score(z*cfg['beta'][scale],y))
        print('scores',key,'temperature',scale,'log loss and Brier',np.mean(scores,axis=0)[1:3])
