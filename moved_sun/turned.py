"""Visits of ../galatea2/film_visits.py in which the Sun has moved. Run from the original dense/ tools.   MODE=panorama|documents [LITE=n RUN=r] python turned.py PROGRAMS OUTDIR BLOCK...
PROGRAMS: folder with film_visits.py, ground.py and terr/. Both visits have a Sun of any hour, drawn again until its direction differs by at least TURN degrees (30). Everything else is drawn as before."""
import os,sys
from pathlib import Path
_P=Path(sys.argv[1]).resolve();sys.argv=[str(_P/'film_visits.py'),*sys.argv[2:]];os.environ['KIND']='any';TURN=float(os.environ.get('TURN','30'))
_a='PROPS=[];OFF=np.zeros(2)';_t=(_P/'film_visits.py').read_text();assert _t.count(_a)==1
_n='''_clock=clock
def clock(rng):
    best=(-1.,None)
    for _ in range(60):
        r=_clock(rng);d=abs((r[0][0][0]-r[0][1][0]+180)%360-180)
        if d>best[0]:best=(d,r)
        if d>=TURN:break
    return best[1]
'''
__file__=str(_P/'film_visits.py');sys.path.insert(0,str(_P));exec(compile(_t.replace(_a,_n+_a),'film_visits','exec'))
