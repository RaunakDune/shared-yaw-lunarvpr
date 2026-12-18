"""Check rotation invariance and relative alignment independently of retrieval."""
import numpy as np
import study as s
from reconstruct import components
s.verify()
errors=[]
for m in (1,3,5,7):
    groups,E,f,L,T=s.inputs(m,True)
    bank=s.Bank(T)
    truth=np.load(f'../panorama/pset{m}.npz')['truth'].reshape(-1,9)
    for ids in groups:
        for R in components(ids,L):
            i=next(iter(R))
            for j in R:
                if i==j:continue
                err=R[j]@s.rotation(truth[i])@s.rotation(truth[j]).T
                errors.append(np.rad2deg(np.arccos(np.clip((np.trace(err)-1)/2,-1,1))))
        for _,z,w in s.reconstruct(ids,L,E,f):
            ref=bank.score(z,w)[0]
            for k in (1,83,359):
                rotated=bank.score(np.roll(z,k),np.roll(w,k))[0]
                assert np.allclose(ref,rotated,atol=1e-6)
    assert bank.score(T[0,::5],np.ones(720,bool))[0][3].argmax()==0
print('relative rotation errors in degrees, n, median and 90th',len(errors),np.percentile(errors,[50,90]))
