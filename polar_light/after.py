"""Intervals for what was compared after the choice.   python after.py      reads data/second_*.npz, data/test_*.npz, data/fresh_cases.csv, writes after.txt
1. Laboratory sandboxes, Curiosity and Apollo film, which earlier studies had scored (second_look.py).
2. The stricter control of light_only.md, n6.pt less n7.pt, on every test.
Intervals: 10,000 bootstrap samples of sandboxes, returns, sets of photographs, places or pieces of the route."""
import csv,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent;L=[];rng=np.random.default_rng(12)
def say(s):print(s);L.append(s)
def diff(x,y):d=np.asarray(x,float)-np.asarray(y,float);n=len(d);b=100*d[rng.integers(0,n,(10000,n))].mean(1);return '%+.1f (%+.1f to %+.1f)'%(100*d.mean(),*np.percentile(b,[2.5,97.5]))
Z={p.stem[7:]:np.load(p) for p in (H/'data').glob('second_*.npz')};one=lambda a:a.astype(float).mean(1) if a.ndim>1 else a.astype(float);K=dict(light='laboratory, other light',side='laboratory, other side',curiosity='Curiosity',film_documents='Apollo, sets of documentation photographs',film_panorama='Apollo, panoramas')
say('Photographs that earlier studies have scored, points gained')
for a,b in (('chosen','galatea2'),('chosen','published'),('round1','published')):
    for k,n in K.items():say('   %-9s less %-9s  %-42s %s'%(a,b,n,diff(one(Z[a][k]),one(Z[b][k]))))
if 'n6' in Z:
    A,B='n6','n7';say('');say('Stricter control: the Sun moves in training (n6) or stands still (n7), share of right places in percent and points gained')
    T={n:np.load(H/f'data/test_{n}.npz') for n in (A,B)};g=sorted({k.split('_')[1] for k in T[A].files if k.startswith('near')},key=int)
    def row(n,x,y):say('   %-42s %5.1f %5.1f   %s'%(n,100*np.mean(x),100*np.mean(y),diff(x,y)))
    for t,n in (('light','new near ground, lamp moved'),('side','new near ground, camera moved')):row(n,*[[T[m][f'near_{i}_{t}'].mean() for i in g] for m in (A,B)])
    for m_ in ('documents','panorama'):row(f'Artemis stations, {m_}, six',*[[T[m][k][0] for k in sorted(T[m].files) if k.startswith(m_)] for m in (A,B)])
    R=list(csv.DictReader(open(H/'data/fresh_cases.csv')))
    for test,n in (('traverse','POLAR Traverse'),('luna','LunaPolaris, ground alone'),('whole','LunaPolaris, whole picture')):
        q=1 if test=='traverse' else 4;H_={m:{} for m in (A,B)}
        for r in R:
            if r['test']==test and r['net'] in H_ and int(r['right'])>=0:H_[r['net']].setdefault((int(r['case'])//q,(r['new'],r['old'])),[]).append(int(r['right']))
        C=sorted({k[0] for k in H_[A]});S=sorted({k[1] for k in H_[A]});N=np.array([[len(H_[A].get((c,s),[])) for s in S] for c in C]);w=rng.multinomial(len(C),np.ones(len(C))/len(C),10000);h=[np.array([[sum(H_[m].get((c,s),[])) for s in S] for c in C]) for m in (A,B)];p=[(x.sum(0)/N.sum(0)).mean() for x in h];b=100*np.nanmean(np.where(w@N>0,(w@(h[0]-h[1]))/np.maximum(w@N,1),np.nan),1);say('   %-42s %5.1f %5.1f   %+.1f (%+.1f to %+.1f)'%(n,100*p[0],100*p[1],100*(p[0]-p[1]),*np.percentile(b,[2.5,97.5])))
    for k,n in K.items():row(n,one(Z[A][k]),one(Z[B][k]))
(H/'after.txt').write_text('\n'.join(L)+'\n')
