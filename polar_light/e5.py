"""Diagnosis 5: the laboratory pictures with a field of view of 23 instead of 14.5 degrees.   python e5.py"""
from nets_pl import *
import json
L={(t,p,s):np.stack([cv2.imread(str(H/f'lab_big/{t}_{p}_{s}_{c}_{k}.jpg'),0) for c in 'LR' for k in range(3)]) for t in T for p in 'AC' for s in SUN};B=Bank();res={}
for n,s in (('pub',322),('ft2',322),('A',224),('C',322)):
    r=lab_score([lab_describe(B.mix(n,1),L,s)]);res[n]={k:v.mean(1).tolist() for k,v in r.items()};print(n,{k:'%.0f (rocks %.0f, others %.0f)'%(100*v.mean(),100*v[ROCKY].mean(),100*np.delete(v,ROCKY,0).mean()) for k,v in r.items()},flush=True)
json.dump(res,open('data/e5.json','w'))
