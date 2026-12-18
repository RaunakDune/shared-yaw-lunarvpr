from pathlib import Path
import hashlib
files=[*Path('.').glob('*.py'),*[Path(x) for x in ['config.json','initial_grid.json','plan.md','features0.npz','features2.npz','features4.npz','features6.npz']]]
prior=Path('../discovery/freeze.sha256')
files.append(prior)
for line in prior.read_text().splitlines():
    h,name=line.split()
    path=prior.parent/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h
    files.append(path)
with open('freeze.sha256','x',newline='\n') as out:
    for path in sorted(files):
        out.write(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.as_posix()+'\n')
