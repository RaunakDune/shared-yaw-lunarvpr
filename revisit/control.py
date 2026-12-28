"""After the test: the same visits with another camera height for the new photographs. Run from the original dense/ tools.   python control.py OUTDIR BLOCK...
visits.py gives both visits of a place the same camera height, and the wrong candidates have others. A network could learn to recognize a height. Here the height of the new visit is drawn again from 1.0 to 1.8 m and everything else stays as it was."""
import sys
from pathlib import Path
f=Path(__file__).resolve().parent/'visits.py';s=f.read_text();i=s.index('def place(j):');k=s.index('slow=table');p=s[i:k]
def once(s,a,b):assert s.count(a)==1,(s.count(a),a);return s.replace(a,b)
p=once(p,"for v,(li,o) in enumerate(zip(suns,feet)):","H0=H\n    for v,(li,o) in enumerate(zip(suns,feet)):\n        H=H0 if v else float(np.random.default_rng(874000+100*REG+j).uniform(1.,1.8))")
__file__=str(f);exec(compile(s[:i]+p+s[k:],str(f),'exec'),globals())
