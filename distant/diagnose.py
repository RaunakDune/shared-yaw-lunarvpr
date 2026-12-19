"""Exploratory station-label permutations and support diagnostics."""
import numpy as np
for tag in ['simulation','apollo']:
    d=np.load(tag+'.npz')
    regions=d['key'][:,0];y=d['y']
    rng=np.random.default_rng(72304)
    count=50000
    perm=np.zeros((count,len(y)),int)
    for m in np.unique(regions):
        ix=regions==m
        perm[:,ix]=np.argsort(rng.random((count,len(np.unique(y[ix])))),axis=1)[:,y[ix]]
    for name in ['blind','blind_all']:
        pred=d[name].argmax(1)
        null=(perm==pred).sum(1)
        hits=(pred==y).sum()
        print(tag,name,'hits',hits,'permutation mean',null.mean(),'upper tail',(1+sum(null>=hits))/(count+1))
    for i in np.flatnonzero(d['pivot'].argmax(1)!=d['visible'].argmax(1)):
        for t in [y[i],d['visible'][i].argmax()]:
            print('region/group',d['key'][i],'candidate',t)
            for name in ['pivot','visible','all']:
                print(name,'probability',d[name][i,t])
            s=d['U'][i,t]+8*d['Z'][i,0,t]
            print('score change',s.max()-d['U'][i,t].max(),'support',d['B'][i,0,t,s.argmax()])
