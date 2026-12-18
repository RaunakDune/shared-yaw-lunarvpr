"""Post-freeze check for simple temperature effects in fusion."""
import numpy as np
import study as s
from contextlib import chdir
import json
s.verify()
for twelve in (False,True):
    data=[]
    for m in (15,16,17):
        x,y,_=s.measure(m,False,twelve)
        with chdir('../panorama'):
            prev,_=s.p.batches(m)
            i=s.p.methods.index('pool')
            pooled=prev[12 if twelve else 0][:,i]*json.load(open('calibration.json'))['12'][i]
        spectral=x[:,s.names.index('full')]*json.load(open('fit.json'))['full']
        data.append((dict(sky=s.e.score(pooled,y),half=s.e.score(.5*pooled,y),
                         full=s.e.score(.5*(pooled+spectral),y)),y))
    s.e.show('12 views' if twelve else 'all', {k:np.concatenate([a[k] for a,y in data]) for k in data[0][0]})
    s.e.paired(data,'half')
