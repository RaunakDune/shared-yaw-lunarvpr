"""Re-estimate simulation settings, replay all scores and verify archived results."""
import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
from polarity import *
verify()
cfg=json.load(open('config.json'))
trained=train_models()
for k,v in trained['models'].items():
    assert v[1:]==cfg['models'][k][1:]
    np.testing.assert_allclose(v[0],cfg['models'][k][0])
for k,v in trained['settings'].items():
    assert v['best']==cfg['settings'][k]['best']
    np.testing.assert_allclose(v['grid'],cfg['settings'][k]['grid'],atol=1e-7)
expected=read('predictions')
run()
new=read('predictions')
assert [(r['region'],r['group'],r['method'],r['pred']) for r in new]==[(r['region'],r['group'],r['method'],r['pred']) for r in expected]
np.testing.assert_allclose([float(r['bits']) for r in new],[float(r['bits']) for r in expected],atol=1e-6)
audit()
polarity()
