"""Checks with a second program that shares no code with film.py or report.py.   python audit.py      needs data/scores.npz and data/known.npz, and STUDIES for the published scores
1. sets.json: no used frame, no frame twice, right place among the candidates once.   2. Counts, chances and log loss from the tables, in plain numpy.   3. Known panoramas against the published scores."""
import json,csv,os,sys
from pathlib import Path
import numpy as np
NF=Path(__file__).resolve().parent;J=json.loads((NF/'sets.json').read_text());D=np.load(NF/'data/scores.npz');CF=json.loads((NF.parent/'hidden_ground/config.json').read_text());bad=0
def check(name,ok):
    global bad;bad+=not ok;print('ok  ' if ok else 'FAIL',name)
want=set((NF/'wanted.txt').read_text().split());fr=[f for s in J['sets'] for f in s['frames']];check('every frame is on the list of unused film',set(fr)<=want);check('no frame twice',len(fr)==len(set(fr)));check('right place once among the candidates',all(s['candidates'].count(s['station'])==1 and s['candidates'][s['true']]==s['station'] for s in J['sets']))
S={(m,k):np.array(v) for m,q in J['sites'].items() for k,v in q.items()};near=min(np.hypot(*(S[str(s['mission']),c]-S[str(s['mission']),s['station']])) for s in J['sets'] for c in s['candidates'] if c!=s['station']);print('     nearest wrong candidate %.0f m from a station'%near)
lse=lambda a,ax=None:(lambda m:np.squeeze(m,ax)+np.log(np.exp(a-m).sum(ax)))(a.max(ax,keepdims=True))
B=np.arange(0,57.1,3.);w=np.exp(-B/15.);w[0]=0;w=w/w.sum()*.5;w[0]=.5;zs=np.array([-1,0,1,2,3.]);zw=-.5*zs**2;zw=zw-lse(zw,0)
def total(T,which):
    """T (photographs, k, z, bend, places) or (photographs, places)."""
    T=T.astype(float)
    if which=='old':return T.sum(0)
    z=zw if which=='new' else np.zeros(1);a=lse(T+z[None,None,:,None,None],2).sum(0)+np.log(w)[None,:,None]-np.log(T.shape[1]);return lse(a.reshape(-1,a.shape[-1]),0)
R={r['set']:r for r in csv.DictReader(open(NF/'new.csv'))};worst=0;n=0
for s in J['sets']:
    k=str(s['set'])
    if k not in R:continue
    r=R[k];t=s['true']
    for m in ('old','plain','new'):
        T=D[f'{k}_{m}'];L=total(T,m);hit=int(L.argmax()==t and (L==L.max()).sum()==1);one=np.mean([(lambda l:l.argmax()==t and (l==l.max()).sum()==1)(total(T[i:i+1],m)) for i in range(len(T))]);l=L*CF['output'][f'drive {m} all']/len(T)**.5;b=(lse(l,0)-l[t])/np.log(2);worst=max(worst,abs(one-float(r[f'one_{m}'])),abs(b-float(r[f'allbits_{m}'])));n+=hit!=int(r[f'all_{m}'])
        rng=np.random.default_rng(77);c=[np.sort(rng.choice(len(T),min(6,len(T)),replace=False)) for _ in range(200 if len(T)>6 else 1)];p=np.mean([(lambda l:l.argmax()==t and (l==l.max()).sum()==1)(total(T[i],m)) for i in c]);r[f'again_{m}']=p
check('station with all photographs, all matchers',n==0);check('single photographs and log loss agree, largest difference %.4f'%worst,worst<.02)
k=[r for r in R.values() if int(r['photographs'])>=3]
for m in ('old','plain','new'):a,b=np.mean([float(r[f'six_{m}']) for r in k]),np.mean([r[f'again_{m}'] for r in k]);check('six photographs %s: %.3f, other random choices %.3f'%(m,a,b),abs(a-b)<.02)
K=np.load(NF/'data/known.npz');P=Path(os.environ['STUDIES']);same=[];dif=[]
for f,name,mine in ((P/'south_pole/data/replay.npz','self','old'),(P/'hidden_ground/data/real_apollo.npz','new','new'),(P/'hidden_ground/data/plain_real_apollo.npz','new','plain')):
    Q=np.load(f);q={(a,b,int(c)):s for a,b,c,v,x,s in zip(Q['set'],Q['part'],Q['panorama'],Q['views'],Q['method'],Q['score']) if v=='six' and x==name}
    for key,t in zip(K['keys'],K['true']):
        a,b,c=str(key).split('|');s=q[a,b,int(c)];s=s[np.isfinite(s)];x=K[f'{key}|six|{mine}'];same.append((s.argmax()==t)==(x.argmax()==t));dif.append(np.abs((x-x.max())-(s-s.max())).max())
check('known panoramas: %d of %d decisions as published, largest difference of a score %.3f'%(sum(same),len(same),max(dif)),all(same))
print('all checks passed' if not bad else f'{bad} checks failed');sys.exit(bool(bad))
