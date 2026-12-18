import hashlib
from pathlib import Path
paths=[*Path('.').glob('*.py'),Path('config.json'),Path('plan.md')]
paths.extend(Path(f'scene{m}.npz') for m in (0,2,4,6))
paths.extend(Path('../'+p) for p in ['dense/evaluate.py','dense/measure.py','dense/terrain.py',
    'perspective/simulate.py','probabilistic_dem/sites.py','apollo16/calibrate.py',
    'transfer/solver_api.py','TerrainPose/solver.cpp'])
with open('freeze.sha256','x',newline='\n') as f:
    for p in sorted(paths):f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n')
