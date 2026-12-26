"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():
    a=[HERE/x for x in ['plan.md','blocks.json','config.json','fit_log.json','link_rot.json','link_off.json','offset.py','scene.py','relink.py','pipeline.py','train_links.py','fit.py','film.py','rings.py','test.py','report.py','checks.py','freeze.py']]
    a+=[ROOT/'uncertain_motion'/x for x in ['model.py','controls.py','links.py','lat.cpp','filt.cpp','build.sh']]
    a+=sorted(p for p in (HERE/'data').glob('*.npz') if p.stem[:4] in('obs3','bank','pose','link') and '4' not in p.stem.split('_')[0][-3])
    a+=[ROOT/p for p in ['persistent/render.py','persistent/study.py','persistent/tracker.py','persistent/config.json','verify/motion.py','verify/measure_rotation.py','trajectory/pack.py','trajectory/integrate.cpp','trajectory/config.json','TerrainPose/maps.npz','TerrainPose/labels.npz']+[f'apollo{m}/{n}.npz' for m in (16,17) for n in ('maps','validation')]+[f'{d}{m}.npz' for m in (15,16,17) for d in ('marginal/input','inverse/prior')]]
    return a
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
