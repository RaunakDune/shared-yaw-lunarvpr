"""Hashes of the programs, the plan, the numbers and the networks. python freeze.py write|check"""
import hashlib,sys
from pathlib import Path
H=Path(__file__).resolve().parent;P=[*sorted(p.name for p in H.glob('*.py') if p.name!='shift.py'),*sorted(p.name for p in H.glob('*.sh')),'plan.md','numbers.json','blocks.json','networks.txt','choose.txt',*(n for n in ('P.pt','Q.pt'))]
if __name__=='__main__':
    s=lambda n:hashlib.sha256((H/n).read_bytes()).hexdigest()
    if sys.argv[1]=='write':(H/'freeze.sha256').write_text('\n'.join(f'{s(n)}  {n}' for n in P)+'\n');print(len(P),'files')
    else:b=[l.split('  ')[1] for l in (H/'freeze.sha256').read_text().splitlines() if (H/l.split('  ')[1]).exists() and s(l.split('  ')[1])!=l.split('  ')[0]];print('freeze intact' if not b else b);sys.exit(bool(b))
