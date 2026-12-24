"""Regenerate scoring and validate released outputs."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pose_check import *
verify()
prior_scores=dict(np.load('scores.npz'))
run()
with np.load('scores.npz') as new:
    for k,v in prior_scores.items():np.testing.assert_allclose(new[k],v,atol=1e-6)
audit()
diagnostic()
