"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():
    a=[HERE/x for x in ['plan.md','blocks.json','link.json','config.json','fit.json','refit_controls.json','build.sh','lat.cpp','filt.cpp','ev.cpp','model.py','links.py','drift.py','cache.py','fit.py','configure.py','controls.py','refit_controls.py','variants.py','ablate.py','converge.py','checks.py','coverage.py','failures.py','scene.py','strip.py','test.py','report.py','freeze.py']]
    a+=sorted(p for p in (HERE/'data').glob('*.npz') if not p.stem.startswith('scores') and int(p.stem.split('_')[0][-3:])<200)
    a+=[ROOT/p for p in ['persistent/render.py','persistent/study.py','persistent/tracker.py','persistent/config.json','verify/motion.py','trajectory/pack.py','trajectory/integrate.cpp','trajectory/config.json','TerrainPose/maps.npz','TerrainPose/labels.npz']+[f'apollo{m}/{n}.npz' for m in (16,17) for n in ('maps','validation')]+[f'{d}{m}.npz' for m in (15,16,17) for d in ('marginal/input','verify/rotation_t','inverse/prior')]]
    return a
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l]
        print('freeze intact' if not bad else bad);sys.exit(bool(bad))
