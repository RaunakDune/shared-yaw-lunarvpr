"""Write or verify the hash manifest. python freeze.py write|check
The two networks are too large for the repository, so their hashes stand in networks.sha256."""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():return [HERE/x for x in ['plan.md','blocks.json','regions.json','config.json','networks.sha256','ce3_inputs.sha256','scan.csv','fetch.py','terrain.py','polar.py','light.py','match.py','run.py','net.py','mare.py','marescenes.py','choose.py','soft.py','fit.py','cal.py','scan.py','ce3_views.py','ce3.py','ce3score.py','replay.py','report.py','freeze.py','test.sh','oldnet.py']]+[ROOT/'sun_heading'/x for x in ['config.json','networks.sha256','photo.py','sunnet.py','joint.py','run.py','apollo.py']]+[ROOT/'flat_sites'/x for x in ['config.json','mare.py','stamp.c','near.py','locate.py','relevel.py','scene.py','baseline.py']]+[ROOT/'camera_offset'/x for x in ['config.json','scene.py','offset.py','report.py']]
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
