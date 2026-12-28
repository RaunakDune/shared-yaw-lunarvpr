"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():return [HERE/x for x in ['plan.md','parse.py','wanted.py','sets.py','doc.py','film.py','report.py','sets.json','data/keep.json','wanted.txt','inputs.sha256','freeze.py']]+[ROOT/'hidden_ground'/x for x in ['config.json','hide.py','rise.py','run.py','real.py','real_plain.py']]+[ROOT/'south_pole'/x for x in ['config.json','networks.sha256','light.py','match.py','run.py','net.py']]+[ROOT/'sun_heading'/x for x in ['config.json','pans.json','apollo12_cameras.csv','sunnet.py','apollo.py','sun.py']]+[ROOT/'flat_sites'/x for x in ['config.json','near.py','locate.py','baseline.py']]+[ROOT/'camera_offset'/x for x in ['config.json','film.py','offset.py']]+[ROOT/'measured_focal'/x for x in ['newfilm.py','focal.npz']]
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
