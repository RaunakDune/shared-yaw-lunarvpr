"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def files():return [HERE/x for x in ['plan.md','blocks.json','galatea2.json','sky.json','networks.sha256','networks.txt','props.py','film_visits.py','ground.py','choose.py','render_train.sh','relevel.sh','suns.sh','sky.py','train.py','describe.py','terrain_g2.py','join.py','galatea2.py','film_match.py','film_describe.py','report.py','test.sh','freeze.py']]+[ROOT/'revisit'/x for x in ['config.json','networks.sha256','visits.py','both.py','film_both.py','globals_ft.py','ground.py','heading.py']]+[ROOT/'new_film'/x for x in ['sets.json','data/keep.json','inputs.sha256','film.py']]+[ROOT/'hidden_ground'/x for x in ['config.json','ground.py','rover.py','hide.py','rise.py','run.py']]+[ROOT/'south_pole'/x for x in ['config.json','networks.sha256','polar.py','light.py','match.py','run.py','net.py']]+[ROOT/'sun_heading'/x for x in ['config.json','pans.json','joint.py','sunnet.py','apollo.py','photo.py']]+[ROOT/'flat_sites'/x for x in ['config.json','mare.py','relevel.py','scene.py']]+[ROOT/'camera_offset'/x for x in ['config.json','scene.py','offset.py']]
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(ROOT/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
