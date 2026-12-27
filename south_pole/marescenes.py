"""Mare panoramas of ../sun_heading/photo.py for the regions of this study. Run from dense/.  python marescenes.py sweeps OUTDIR REGION..."""
import os,sys
from pathlib import Path
_H=Path(__file__).resolve().parent;_S=Path(os.environ['SUNDIR']).resolve();s=(_S/'photo.py').read_text();a="B=json.loads((SUN/'regions.json').read_text())";assert s.count(a)==1
__file__=str(_S/'photo.py');exec(compile(s.replace(a,f"B=json.loads(Path({str(_H/'regions.json')!r}).read_text())"),'photo','exec'))
