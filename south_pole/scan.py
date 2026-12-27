"""Table of the development runs. python scan.py NAME...    writes scan.csv"""
import sys,csv,json,numpy as np
from cal import fit
o=[]
for n in sys.argv[1:]:
    d=np.load(f'data/dev_{n}.npz');q=json.loads(str(d['q']));s=json.loads(str(d['s']))
    for l in dict.fromkeys(d['links']):
        for w in dict.fromkeys(d['views']):
            for m in dict.fromkeys(d['method']):
                k=(d['links']==l)&(d['views']==w)&(d['method']==m)
                if k.any():b,g=fit(d['score'][k],d['site'][k].astype(int));o.append(dict(run=n,blocks=' '.join(map(str,np.unique(d['block']))),**{a:q.get(a) for a in ('lim','kd','vd','two','delta','rough','cast','s0')},**{a:s.get(a) for a in ('eps','own','soft','flat')},links=l,views=w,method=m,correct=int(d['hit'][k].sum()),n=int(k.sum()),bits=round(float(b),3),multiplier=round(float(g),3)))
with open('scan.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(o[0]));w.writeheader();w.writerows(o)
print(len(o),'rows')
