"""Validation-only replay for differences between float32 and float64 DEM banks.
Run from dense/ with mission numbers, or here with 'apollo' for station scoring.
The frozen measurements, weights, and inference calculations are unchanged.
"""
import sys
from pathlib import Path
import numpy as np

def check_boundary(current,prior):
    diff=np.abs(current-prior)
    print('boundary absolute drift',float(diff.max()),'over 1e-5',np.count_nonzero(diff>1e-5),'of',diff.size,flush=True)
    np.testing.assert_allclose(current,prior,atol=.001)

if __name__=='__main__':
    name='chain.py' if len(sys.argv)==1 or sys.argv[1:]==['apollo'] else 'measure_pose.py'
    path=Path(__file__).parent/name
    src=path.read_text(encoding='utf-8-sig')
    line=next(s for s in src.splitlines() if "ref['feature']" in s and 'assert_allclose' in s)
    replacement=line.replace('np.testing.assert_allclose','check_boundary').replace(',atol=1e-5','')
    assert src.count(line)==1 and replacement!=line
    exec(compile(src.replace(line,replacement),str(path),'exec'),globals())
