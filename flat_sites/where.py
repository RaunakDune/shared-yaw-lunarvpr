"""Relief of the real ground (LDEM 128) at the centers of regions, before they are used. No photograph or skyline.  python where.py"""
import json,sys
from mare import *
B=json.loads((HERE/'regions.json').read_text())
for k,b in B.items():
    f=Far(*b['center']);v=np.arange(-8000,8001,250.);x,y=np.meshgrid(v,v);z=f(x,y);g=np.arange(-32000,32001,1000.);X,Y=np.meshgrid(g,g);w=f(X,Y);r=np.hypot(X,Y);a=np.degrees(np.arctan((w-np.median(z))[r>8000]/r[r>8000]-r[r>8000]/2/R));print(k,b['split'],b['center'],'height SD within 8 km %.0f m, range %.0f m, highest distant relief %.1f deg'%(z.std(),np.ptp(z),a.max()))
