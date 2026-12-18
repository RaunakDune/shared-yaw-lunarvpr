from pathlib import Path
import hashlib
files=list(Path('.').glob('*.py'))+[Path(s) for s in ['plan.md','surface_tiles.npz','config.json']]
for folder in ['pivot_ba','spectral','adjustment','panorama','dense','TerrainPose','apollo16','apollo17']:
    root=Path('..')/folder
    files.extend(root.glob('*.py'))
    for glob in {'pivot_ba':['tracks*.npz'],'adjustment':['proposals*.npz','strata*.npz'],
                 'spectral':['links*.npz','texture*.npz'],'panorama':['pset*.npz','profiles_pan.npz'],
                 'dense':['evidence1?.npz']}.get(folder,['validation.npz','maps.npz','labels.npz','observations.npz']):
        files.extend(root.glob(glob))
with open('freeze.sha256','x',newline='\n') as f:
    for s in sorted(files):
        f.write(hashlib.sha256(s.read_bytes()).hexdigest()+'  '+s.as_posix()+'\n')
