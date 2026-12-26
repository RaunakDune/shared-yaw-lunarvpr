"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():
    a=[HERE/x for x in ['plan.md','calibrate.py','focal.csv','focal.npz','regional.py','maps.py','sites.json','maps.npz','panoramas.py','panoramas.json','tree.sh','patch.py','photos.py','desp.py','dense_scores.py','newfilm.py','score.py','rescore.py','report.py','freeze.py']]+sorted((HERE/'data').glob('film_*.npz'))
    a+=[ROOT/'camera_offset'/x for x in ['config.json','link_rot.json','link_off.json','offset.py','pipeline.py','film.py','test.py','report.py']]+[ROOT/x for x in ['uncertain_motion/lat.cpp','uncertain_motion/filt.cpp','marginal/chain.py','marginal/config.json','continuous/config.json','contrast/config.json','dense_learning/config.json','dense/fit.json','panorama/calibration.json','trajectory/config.json']]
    return a
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
