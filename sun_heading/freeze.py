"""Write or verify the hash manifest. python freeze.py write|check       The two networks are too large for the repository, so their hashes stand in networks.sha256."""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():return [HERE/x for x in ['plan.md','regions.json','config.json','networks.sha256','scan.csv','pans.json','times.csv','solar.csv','photo.py','choose.py','sunnet.py','other.py','joint.py','run.py','fit.py','film2.py','sun.py','apollo.py','report.py','freeze.py']]+[ROOT/'flat_sites'/x for x in ['config.json','mare.py','stamp.c','near.py','locate.py','relevel.py','scene.py','amaps.py','film.py']]+[ROOT/'measured_focal'/x for x in ['focal.npz','panoramas.json','newfilm.py']]+[ROOT/'orientation'/x for x in ['solar.csv','times.csv']]
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
