import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from diagnose import diagnostic,read,run,audit
from sensitivity import sensitivity
ref=read('decisions')
run()
assert [(r['region'],r['group'],r['method'],r['pred']) for r in ref]==[(r['region'],r['group'],r['method'],r['pred']) for r in read('decisions')]
audit()
diagnostic()
sensitivity()
