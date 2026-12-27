"""Six more flat places for the test, drawn from LDEM 128 alone like ../sun_heading/choose.py, skipping a gap in the strips at longitude zero, and at least 100 km from every region used in ../flat_sites, ../sun_heading and ../south_pole.  FLAT=... SUNDIR=... POLE=... SRC=... python choose.py"""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;SD=Path(os.environ.get('SUNDIR',HERE.parent/'sun_heading'));PD=Path(os.environ.get('POLE',HERE.parent/'south_pole'));s=(SD/'choose.py').read_text();a="used=[r['center'][1:] for r in json.loads((FLAT/'regions.json').read_text()).values()]"
assert a in s;s=s.replace(a,a+"+[r['center'][1:] for f in (SUN,PD) for r in json.loads((f/'regions.json').read_text()).values()]").replace('default_rng(41)','default_rng(53)').replace('len(T)==10','len(T)==6').replace('{31+k}','{801+k}').replace('if z.std()<50','if 1<z.std()<50');__file__=str(SD/'choose.py');exec(compile(s,'choose','exec'))
