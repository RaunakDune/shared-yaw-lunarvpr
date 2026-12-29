"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;G2=HERE.parent/'galatea2'
def files():return [HERE/x for x in ['plan.md','cautious.json','blocks.json','choose.txt','calibrate.txt','cautious.py','shift.py','shift.sh','polar.sh','apollo_match.py','apollo_describe.py','lab.py','lab_crop.py','lab_get.py','lab.sha256','report.py','freeze.py','fresh/fresh_sets.py','fresh/get.sh','fresh/sets.json','fresh/used.json','fresh/data/keep.json']]+[G2/'freeze.sha256']
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(HERE.parent).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:
        bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(HERE.parent/l.split('  ')[1])!=l];r=subprocess.run([sys.executable,str(G2/'freeze.py'),'check']).returncode;print('freeze intact' if not bad else bad);sys.exit(bool(bad) or r)
