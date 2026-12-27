"""Six more flat places for the test of the unknown bend, drawn from LDEM 128 alone like ../sun_heading/choose.py and at least 100 km from every region used there or before.  FLAT=... SUNDIR=... SRC=... python choose.py"""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;SD=Path(os.environ.get('SUNDIR',HERE.parent/'sun_heading'));s=(SD/'choose.py').read_text();a="used=[r['center'][1:] for r in json.loads((FLAT/'regions.json').read_text()).values()]"
assert a in s;s=s.replace(a,a+"+[r['center'][1:] for r in json.loads((SUN/'regions.json').read_text()).values()]").replace('default_rng(41)','default_rng(47)').replace('len(T)==10','len(T)==6').replace('{31+k}','{51+k}');__file__=str(SD/'choose.py');exec(compile(s,'choose','exec'))
