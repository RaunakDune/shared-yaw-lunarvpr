"""Draw ten test regions from the relief of LDEM 128 alone: flat ground at least 100 km from every region used before.  FLAT=... SRC=... python choose.py"""
import os,sys,json
from pathlib import Path
SUN=Path(__file__).resolve().parent;FLAT=Path(os.environ.get('FLAT',SUN.parent/'flat_sites'));sys.path.insert(0,str(FLAT))
from mare import *
used=[r['center'][1:] for r in json.loads((FLAT/'regions.json').read_text()).values()];v=lambda a,b:np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]);far=lambda p,q:1737.4*np.arccos(np.clip(v(*np.deg2rad(p))@v(*np.deg2rad(q)),-1,1))
g=np.arange(-8000,8001,250.);x,y=np.meshgrid(g,g);h=np.arange(-32000,32001,1000.);X,Y=np.meshgrid(h,h);C=[]
for band in (8,17,22,32,45,-8,-21):
    for lon in np.arange(-75,75.1,1.5):
        f=Far(band,float(band),float(lon));z=f(x,y);w=f(X,Y);r=np.hypot(X,Y);a=np.degrees(np.arctan((w-np.median(z))[r>8000]/r[r>8000]-r[r>8000]/2/R)).max()
        if z.std()<50 and np.ptp(z)<250 and a<3 and all(far((band,lon),u)>100 for u in used):C.append((band,float(band),float(lon),round(float(z.std())),round(float(a),1)))
print(len(C),'flat places');rng=np.random.default_rng(41);T=[]
for i in rng.permutation(len(C)):
    if all(far(C[i][1:3],t[1:3])>150 for t in T):T.append(C[i])
    if len(T)==10:break
for k,t in enumerate(T):print(f'"{31+k}":{{"split":"test","center":[{t[0]},{t[1]},{t[2]}]}},','height SD',t[3],'highest far relief',t[4])
