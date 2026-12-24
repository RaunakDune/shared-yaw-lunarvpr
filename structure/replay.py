"""Rebuild from the published observations with one CPU thread."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
from diagnose import *
verify()
original=dict(np.load('scores.npz'))
for m in train+cal+test+real:build(m)
evaluate()
for k,v in original.items():np.testing.assert_allclose(np.load('scores.npz')[k],v,atol=1e-6)
audit()
run()
