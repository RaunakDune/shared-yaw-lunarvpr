"""Write or verify the hash manifest. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def files():return sorted([p for p in HERE.glob('*.py')])+[HERE/x for x in ('plan.md','networks.sha256','inputs.sha256','chosen.json') if (HERE/x).exists()]
if __name__=='__main__':
    line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(HERE.parent).as_posix()
    if sys.argv[1]=='write':(HERE/'freeze.sha256').write_text('\n'.join(map(line,files()))+'\n');print(len(files()),'files')
    else:bad=[l for l in (HERE/'freeze.sha256').read_text().splitlines() if line(HERE.parent/l.split('  ')[1])!=l];print('freeze intact' if not bad else bad);sys.exit(bool(bad))
