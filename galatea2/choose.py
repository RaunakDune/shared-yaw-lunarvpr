"""Six more flat places for the test of Galatea2, drawn from LDEM 128 alone as in ../revisit/choose.py, at least 100 km from every region used before.  FLAT=... SUNDIR=... POLE=... HG=... SRC=... REVISIT=... python choose.py"""
import os,json
from pathlib import Path
RV=Path(os.environ.get('REVISIT',Path(__file__).resolve().parent.parent/'revisit')).resolve();s=(RV/'choose.py').read_text()
for a,b in (("(HG/'blocks.json').read_text()).values() if 'center' in b]","(HG/'blocks.json').read_text()).values() if 'center' in b]+[b['center'][1:] for b in json.loads((RV/'blocks.json').read_text()).values() if 'center' in b]"),("'default_rng(67)'","'default_rng(71)'"),("'{901+k}'","'{921+k}'")):assert s.count(a)==1,a;s=s.replace(a,b)
__file__=str(RV/'choose.py');exec(compile(s,'choose_rv','exec'))
