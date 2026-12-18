from pathlib import Path
import hashlib
paths=[*Path('.').glob('*.py'),*Path('.').glob('input*.npz'),Path('config.json'),Path('plan.md')]
for folder in ['continuous','semantic']:
    p=Path('../'+folder+'/freeze.sha256')
    paths.append(p)
    for line in p.read_text().splitlines():
        h,name=line.split()
        q=p.parent/name
        assert hashlib.sha256(q.read_bytes()).hexdigest()==h
        paths.append(q)
for s in ['spectral/sweep_links.py','multibase/overlap.py','pivot_ba/extract_tracks.py']:
    paths.append(Path('../'+s))
with open('freeze.sha256','x',newline='\n') as f:
    for p in sorted(set(paths)):f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n')
