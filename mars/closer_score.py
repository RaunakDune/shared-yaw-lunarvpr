"""Returns of pairs_time.json. python closer_score.py      needs OUT_new.npz of `score.py describe` with FRAMES=frames_new.json, writes closer.txt"""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;P=json.loads((H/'pairs_time.json').read_text());F=json.loads((H/'frames_time.json').read_text());out=[];say=lambda s:(print(s),out.append(s));pick=lambda n:np.unique(np.rint(np.arange(6)*n/6).astype(int));rng=np.random.default_rng(6)
def get(n):a=np.load(H/f'{n}.npz');b=np.load(H/f'{n}_new.npz');return lambda k:a[k] if k in a.files else b[k]
say(f'{len(P)} returns with {min(len(p["others"]) for p in P)} to 10 wrong places that were photographed closer in time than the right one. Guessing {np.mean([1/(1+len(p["others"])) for p in P])*100:.0f}%, the closest in time 0%.');K={}
for name,N in (('SALAD as published',('pub',)),('network of ../revisit',('ft2',)),('Galatea2, both networks',('A','C'))):
    R=[get(n) for n in N];h=[];b=[]
    for p in P:
        q=str(p['new']);i=pick(len(F[q]));w=np.mean([r(q+'w')[i] for r in R],0) if N[0]=='A' else np.ones(len(i));s=np.array([(np.mean([r(q)[i]@r(str(o)).T for r in R],0).max(1)*w).mean() for o in (p['old'],*p['others'])]);h.append(s.argmax()==0);b.append((s[0]>s[1:]).mean())
    h=np.array(h,float);z=h[rng.integers(0,len(h),(20000,len(h)))].mean(1);K[name]=h;say('   %-26s six photographs: %d of %d, %.0f%% [%.0f, %.0f], beats %.0f%% of the wrong places'%(name,h.sum(),len(h),100*h.mean(),*100*np.percentile(z,[2.5,97.5]),100*np.mean(b)))
(H/'closer.txt').write_text('\n'.join(out)+'\n')
