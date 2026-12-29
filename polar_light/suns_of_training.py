import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
for name,d in (('film-like','../galatea2/train'),('clean','../revisit/train')):
    f=sorted(Path(d).glob('*.npz'));
    def one(p):
        z=np.load(p);s=z['sun'];o=np.asarray(z['off']).ravel();return abs((s[0,0]-s[1,0]+180)%360-180),s[0,1],s[1,1],np.hypot(*o[:2]),str(z['kind'])
    with ThreadPoolExecutor(8) as ex:a=list(ex.map(one,f))
    k=np.array([x[4] for x in a]);a=np.array([x[:4] for x in a]);print(name,len(a),'pairs; direction of the Sun changes by less than 10 deg %.0f%%, 10 to 30 %.0f%%, 30 to 60 %.0f%%, more than 60 %.0f%%'%tuple(100*np.histogram(a[:,0],[0,10,30,60,181])[0]/len(a)),'; Sun below 12 deg in %.0f%% of the visits'%(100*np.mean(a[:,1:3]<12)),'; median distance between the visits %.1f m, within 3 m %.0f%%'%(np.median(a[:,3]),100*np.mean(a[:,3]<3)))
