"""After the test: scores of all nineteen photographs on a grid of places around the listed coordinate, in case the coordinate and the map disagree.  python ch3grid.py"""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;src=(HERE/'ch3.py').read_text();sys.argv=['ch3.py','score']
a="C=np.r_[[[0.,0.]],places(10,600,5000),places(200,300,8000)];";assert src.count(a)==1
src=src.replace(a,"g_=np.arange(-600,601,100.);C=np.array([[0.,0.]]+[[x,y] for x in g_ for y in g_ if x or y]+[[0.,0.]]*42);")
src=src.replace("sets=[np.arange(11)]+[np.r_[0,11+20*b+np.arange(20)] for b in range(10)]","sets=[np.r_[0,1+20*b+np.arange(20)] for b in range(9)]").replace("+[('all, one position',list(range(n)))]","").replace("D/'scores.npz'","D/'scores_grid.npz'")
__file__=str(HERE/'ch3.py');exec(compile(src,'ch3','exec'))
Z=np.load(D/'scores_grid.npz')
for m in ('none','frozen','new'):
    L={(0.,0.):0.}
    for b in range(9):
        q=np.sum([Z[f'{m}|{i}|{b}'] for i in range(19)],0)
        for k in range(1,21):
            c=tuple(C[1+20*b+k-1])
            if c!=(0.,0.):L[c]=float(q[k]-q[0])
    g=np.array([[L[(x,y)] for x in g_] for y in g_[::-1]]);print(m,'score relative to the listed coordinate, north up, 100 m steps');print(np.round(g).astype(int));print('best',sorted(L.items(),key=lambda t:-t[1])[:5])
