"""Looks after the tests, none of them planned.   GALATEA=repository python after.py       writes after.txt
1. The laboratory pictures with SALAD as published and with the image network before film-like training. 2. How far the fresh photographs and those of the simulation look alike in general. 3. The two scores against the number of photographs."""
import sys,os,json,csv
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;out=[];say=lambda *a:(print(*a,flush=True),out.append(' '.join(map(str,a))))
SUN=('030','180','270','350');T=[f'{i:02d}' for i in range(1,13)];V={'light':[(p,a,p,b) for p in 'AC' for a in SUN for b in SUN if a!=b],'side':[(p,a,q,b) for p,q in ('AC','CA') for a in SUN for b in SUN]}
say('laboratory, share of the twelve sandboxes found by the weighted mean of the largest cosines')
for name,N in (('SALAD as published',('pub',)),('network of ../revisit',('ft2',)),('both networks of Galatea2',('A','C'))):
    R=[np.load(H/f'data/lab_{n}.npz') for n in N];o=[]
    for t,L in V.items():
        for k,i in (('one',None),('six',range(6))):
            h=[]
            for p,a,q,b in L:
                for j in range(12):
                    m=np.stack([np.mean([r[f'{T[j]}{q}{b}']@r[f'{s}{p}{a}'].T for r in R],0).max(1) for s in T]);w=np.mean([r[f'{T[j]}{q}{b}w'] for r in R],0) if N[0]=='A' else np.ones(6);h.append(np.mean([(m[:,x]).argmax()==j for x in range(6)]) if i is None else (m*w).mean(1).argmax()==j)
            o.append(f'other {t}, {k} %.0f%%'%(100*np.mean(h)))
    say('  %-28s'%name,', '.join(o))
g=np.mean([np.mean([r['01A030']@r['06C270'].T for r in [np.load(H/f'data/lab_{n}.npz') for n in ('A','C')]])])
say('largest cosine of a new photograph with the old ones of one place, mean over all places that are not right')
import cautious as C
def level(cs):
    a=[]
    for c in cs:x=c.under(0.).amax(-1).cpu().numpy();own=np.arange(len(x)) if c.own is None else c.own.cpu().numpy();a.append(x[own!=c.t].mean())
    return np.mean(a),np.std(a)
_r=np.random.default_rng;np.random.default_rng=lambda s=None:_r([abs(int(v)) for v in s] if isinstance(s,(list,tuple)) else s)
for n,(t,k) in {'simulation, calibration ground, as rendered':('calibrate','clean'),'the same, mix':('calibrate','mix'),'the same, hard':('calibrate','hard'),'the same, wreck':('calibrate','wreck'),'known film':('film','clean'),'fresh film':('fresh','clean')}.items():
    cs=C.load(t,'A+C',k,'documents',1)
    if t=='fresh':say('  %-46s %.3f, spread %.3f'%(n+' at stations',*level([c for c in cs if c.t>=0])));cs=[c for c in cs if c.t<0];n+=' on the way'
    say('  %-46s %.3f, spread %.3f'%(n,*level(cs)))
v=[np.mean([np.load(H/f'data/lab_{n}.npz')[f'{t}A030']@np.load(H/f'data/lab_{n}.npz')[f'{s}C270'].T for n in ('A','C')],0).max(1).mean() for t in T for s in T if s!=t];say('  %-46s %.3f'%('laboratory, other side',np.mean(v)))
(H/'after.txt').write_text('\n'.join(out)+'\n')
