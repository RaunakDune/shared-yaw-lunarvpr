"""Error of the Sun heading on the simulated test photographs by direction, for the figure.  python simerror.py      writes data/sim_error.npz"""
from headings import *
T=[];E=[]
for r in range(31,41):
    for j in range(11):z=np.load(SUN/f'data/sun{r}_{j}.npz');p=peak(z['logp'])[0];T+=list(wrap(z['rel']));E+=list(wrap(z['rel']-p))
T,E=np.array(T),np.array(E);np.savez_compressed(SUN/'data/sim_error.npz',true=T.astype('f'),error=E.astype('f'));print(len(T),'photographs, median error %.1f, 90%% below %.1f, beyond 30 degrees %.2f%%'%(np.median(abs(E)),np.percentile(abs(E),90),100*np.mean(abs(E)>30)))
