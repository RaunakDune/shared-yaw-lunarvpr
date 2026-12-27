"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():return [HERE/x for x in ['plan.md','blocks.json','config.json','scan.csv','inputs.sha256','ground.py','rover.py','rise.py','hide.py','run.py','cal.py','fit.py','scan.py','choose.py','soft.py','real.py','surveyor.py','surveyor_sky.py','surveyor_ground.py','report.py','freeze.py','test.sh']]+[ROOT/'south_pole'/x for x in ['config.json','networks.sha256','polar.py','light.py','match.py','run.py','net.py']]+[ROOT/'sun_heading'/x for x in ['config.json','photo.py','sunnet.py','joint.py','apollo.py']]+[ROOT/'flat_sites'/x for x in ['config.json','mare.py','stamp.c','near.py','locate.py','relevel.py','scene.py','baseline.py']]+[ROOT/'camera_offset'/x for x in ['config.json','scene.py','offset.py','report.py']]
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
