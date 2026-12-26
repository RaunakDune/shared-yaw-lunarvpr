"""Added after the freeze: do the NAC terrain models of Apollo 11, 12 and 14 line up with SLDEM2015?  python registration.py SRC"""
import sys
from maps import *
E={m:np.load(SRC/f'sldem/sldem{m}.npy') for m in (11,12,14)};rng=np.random.default_rng(0)
for m in (11,12,14):
    z,index=nac(m);lm=SITES[str(m)]['LM'];P=np.array([[lm[0]+rng.uniform(-.1,.1),lm[1]+rng.uniform(-.1,.1)] for _ in range(6000)]);h=np.array([read(z,*[[v] for v in index(p)])[0] for p in P]);ok=np.flatnonzero(np.isfinite(h))[:1500];best={}
    for dy in range(-4,5,2):
        for dx in range(-4,5,2):e=np.array([read(E[m],*[[v] for v in np.array(geo(p,0.,0.,TOP[m])).ravel()+(dy,dx)])[0] for p in P[ok]]);best[dy,dx]=(float(np.std(h[ok]-e)),float(np.corrcoef(h[ok],e)[0,1]))
    k=min(best,key=lambda q:best[q][0]);print('Apollo %d, %d points: heights correlate at %.3f, SD of the difference %.1f m, best shift in SLDEM pixels of 59 m %s'%(m,len(ok),best[0,0][1],best[0,0][0],k))
