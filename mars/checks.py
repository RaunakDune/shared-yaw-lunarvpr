"""Could something other than the place give the answer away? And how sure are the scores?   python checks.py      writes checks.txt"""
import sys,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'cautious'));sys.argv=['checks.py','none']
import cautious as C
F=json.loads((H/'frames.json').read_text());P=json.loads((H/'pairs.json').read_text());W=json.loads((H/'waypoints.json').read_text());out=[];say=lambda s:(print(s,flush=True),out.append(s));sol=[int(w['sol']) for w in W];R={n:np.load(H/f'{n}.npz') for n in ('pub','ft2','A','C')};pick=lambda n:np.unique(np.rint(np.arange(6)*n/6).astype(int))
def hour(i):h=[(lambda t:(int(t[11:13])+int(t[14:16])/60)*24/24.6597)(x[4]) for x in F[str(i)]];return np.median(h)
def scores(p,N):
    q=str(p['new']);i=pick(len(F[q]));M=np.array([np.mean([R[n][q][i]@R[n][str(o)].T for n in N],0).max(1) for o in (p['old'],*p['others'])]);return M,(np.mean([R[n][q+'w'][i] for n in N],0) if N[0]=='A' else np.ones(len(i)))
near=np.array([int(np.argmin([abs(sol[p['new']]-sol[o]) for o in (p['old'],*p['others'])]))==0 for p in P]);say(f'the old panorama of the same place is the latest of the eleven in {near.sum()} of {len(P)} returns')
Y=np.array([(lambda y:(y[0]-np.array(y[1:])))([W[o]['yaw'] for o in (p['new'],p['old'],*p['others'])]) for p in P]);d=np.abs((Y+180)%360-180);say(f'its rover heading is the closest to the new one in {(d.argmin(1)==0).sum()}')
for name,N in (('SALAD as published',('pub',)),('Galatea2',('A','C'))):
    h=np.array([(lambda M,w:(M*w).mean(1).argmax()==0)(*scores(p,N)) for p in P]);say(f'{name}: right {h.sum()} of {len(P)}, where the right panorama is the latest {h[near].sum()} of {near.sum()}, elsewhere {h[~near].sum()} of {(~near).sum()}')
g=np.array([sol[p['new']]-sol[p['old']] for p in P]);D=np.array([p['distance'] for p in P])
for a,b in ((10,30),(30,60),(60,400)):k=(g>=a)&(g<b);say(f'  {a} to {b} sols in between: {h[k].sum()} of {k.sum()}')
for a,b in ((0,10),(10,20),(20,26)):k=(D>=a)&(D<b);say(f'  {a} to {b} m apart: {h[k].sum()} of {k.sum()}')
for m in ('documents','panorama'):
    O=C.old(json.loads((C.G2/'galatea2.json').read_text())[m]);L=json.loads((C.H/'cautious.json').read_text())[m];r={}
    for a,law in (('old',O),('new',L)):
        for p in P:
            M,w=scores(p,('A','C'));n=len(w)
            for s,k in (('here',np.ones(11,bool)),('gone',np.arange(11)>0)):
                x=law['a']*w*(M-law['b']-law['l']*M[k].mean(0));x=np.logaddexp(x+np.log(1-law['q']),np.log(law['q'])) if law['q'] else x;e=C.whether((x.sum(1)*C.growth(n,law))[None],k,law);r.setdefault((a,s),[]).append(C.elsewhere(e,k,0));
                if s=='here':r.setdefault((a,'which'),[]).append((C.surprise(e[0],0),0))
    f=lambda a,s,i=0:np.mean([x[i] for x in r[a,s]]);say(f'laws for {m}, six photographs, heading unknown, bits: which of the eleven old {f("old","which"):.2f} new {f("new","which"):.2f} (even guess 3.46) | one of them or elsewhere, place among them old {f("old","here"):.2f} new {f("new","here"):.2f}, not among them old {f("old","gone"):.2f} new {f("new","gone"):.2f} (silence 4.46 and 1) | chance of elsewhere when it is right old {f("old","gone",1):.2f} new {f("new","gone",1):.2f}')
(H/'checks.txt').write_text('\n'.join(out)+'\n')
