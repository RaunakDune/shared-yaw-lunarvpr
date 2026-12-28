"""Six more flat places for the test, drawn from LDEM 128 alone like ../hidden_ground/choose.py, at least 100 km from every region used in the earlier studies.  FLAT=... SUNDIR=... POLE=... HG=... SRC=... python choose.py"""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;HG=Path(os.environ.get('HG',HERE.parent/'hidden_ground')).resolve();s=(HG/'choose.py').read_text();USED=[b['center'][1:] for b in json.loads((HG/'blocks.json').read_text()).values() if 'center' in b]
a="for r in json.loads((f/'regions.json').read_text()).values()]\")";assert s.count(a)==1;s=s.replace(a,a[:-2]+"+USED\")").replace("exec(compile(s,'choose','exec'))","exec(compile(s,'choose','exec'),{**globals(),'USED':USED})")
for x,y in (("'default_rng(53)'","'default_rng(67)'"),("'{801+k}'","'{901+k}'")):assert s.count(x)==1;s=s.replace(x,y)
__file__=str(HG/'choose.py');exec(compile(s,'choose_hg','exec'))
