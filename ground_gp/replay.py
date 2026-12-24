"""Recreate local caches and rerun all tables from archived camera observations."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from checks import check,verify,train,cal,test,real,np,prepare,run
from oracle import diagnostic
verify()
ref=dict(np.load('scores.npz'))
for m in train+cal+test+real:prepare(m)
run()
with np.load('scores.npz') as new:
    for k,v in ref.items():np.testing.assert_allclose(new[k],v,atol=1e-6)
check()
diagnostic()
