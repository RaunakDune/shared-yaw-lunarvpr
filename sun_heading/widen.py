"""Added after the freeze: the Apollo scores again after what headings.py and bend.py showed. A diagnosis, not a test.  python widen.py eva2|new|known wide|straight
wide       every photograph keeps the azimuth the network finds most likely, with a normal error of 14 degrees, 1.48 times the median error at Apollo 12
straight   the azimuth is corrected with B of its film from bend.csv, which uses no map and no measured heading, and gets a normal error of 6 degrees
All other settings stay."""
import sys,os,csv
from pathlib import Path
SUN=Path(__file__).resolve().parent;MODE=sys.argv[2];src=(SUN/'apollo.py').read_text()
BEND={r['film']:float(r['B']) for r in csv.DictReader(open(SUN/'bend.csv'))}
def film(tag):
    k,i=tag.rsplit('_',1);i=int(i);return 'Apollo 12 traverse' if k=='eva2' else f'Apollo {k[5:]}, known' if k!='new' else 'Apollo 11' if i<5 else 'Apollo 12' if i<12 else 'Apollo 14' if i<21 else 'Apollo 15 and 17, new'
def r(a,b):
    global src
    assert src.count(a)==1,a;src=src.replace(a,b)
r("lp=z['logp'];","lp=redo(z['logp'],tag);");r("if __name__=='__main__':",'''def redo(l,tag):
    from headings import peak;from bend import straight
    c=peak(l)[0];c,sd=(c,14.) if MODE=='wide' else (straight(c,BEND[film(tag)]),6.);d=(np.arange(BINS)*5.-c[:,None]+180)%360-180;q=-.5*(d/sd)**2;return q-np.logaddexp.reduce(q,1)[:,None]
if __name__=='__main__':''')
r("if views=='all':t=locate","if False:t=locate");r("data/apollo_{which}.npz","data/apollo_{which}_"+MODE+".npz");sys.argv=[sys.argv[0],sys.argv[1]];exec(compile(src,'apollo-again','exec'))
