"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():
    a=[HERE/x for x in ['plan.md','regions.json','config.json','scan.csv','mare.py','stamp.c','near.py','locate.py','relevel.py','scene.py','lander.py','film.py','amaps.py','run.py','bank.py','baseline.py','fit.py','apollo.py','report.py','freeze.py']]
    a+=[ROOT/'camera_offset'/x for x in ['config.json','link_off.json','offset.py','scene.py','film.py','pipeline.py','test.py','report.py']]+[ROOT/'measured_focal'/x for x in ['focal.npz','panoramas.json','sites.json','maps.npz','newfilm.py','score.py']]+[ROOT/'persistent/render.py',ROOT/'uncertain_motion/lat.cpp',ROOT/'uncertain_motion/filt.cpp']
    return a
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
