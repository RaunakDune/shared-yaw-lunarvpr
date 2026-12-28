"""Results for the film of film.py.   python report.py new|known      writes MODE.csv, one row for every set of photographs, and prints the summary
Six: mean over 200 random choices of six photographs of the set (all of them if there are fewer) of whether the right place has the highest score, the same choices for all matchers. All: every photograph of the set. Ties count as misses.
Intervals: 10,000 resamples of the stations with all their sets. Log loss: scores divided by the square root of the number of photographs and multiplied by the factor that ../hidden_ground fitted on simulated drives."""
import sys,os,json,csv
from pathlib import Path
NF=Path(__file__).resolve().parent;MODE=sys.argv[1];sys.argv=[sys.argv[0],'x'];sys.path.insert(0,str(NF));import numpy as np
exec(compile((NF/'film.py').read_text().split("\nif __name__=='__main__':")[0].replace("MODE=sys.argv[1];",""),'film','exec'));MS=('old','plain','new')
OUT={k:H.CFG['output'][f'drive {k} all'] for k in MS};torch.set_grad_enabled(False)
def best(L):L=num(L);return int(L.argmax()) if (L==L.max()).sum()==1 else -1
def loss(L,n,k,t):l=L.double()*OUT[k]/n**.5;return float(-(l[t]-torch.logsumexp(l,0)))/np.log(2)
def boot(d,c,n=10000):
    """95% interval of the mean of d, resampling the clusters c."""
    u=np.unique(c);s=np.array([d[c==a].sum() for a in u]);m=np.array([(c==a).sum() for a in u]);i=np.random.default_rng(881000).integers(0,len(u),(n,len(u)));b=s[i].sum(1)/m[i].sum(1);return np.percentile(b,[2.5,97.5])
def flips(d,c,n=100000):
    """Chance of a mean this large when the sign of every station is random (one sided)."""
    u=np.unique(c);s=np.array([d[c==a].sum() for a in u]);r=np.random.default_rng(882000).choice([-1.,1.],(n,len(u)))@s;return float((r>=s.sum()-1e-9).mean())
rows=[]
if MODE=='new':
    J=json.loads((NF/'sets.json').read_text())['sets'];D=np.load(NF/'data/scores.npz');L=[(str(s['set']),s['mission'],s['station'],s['eva'],s['true'],len(s['candidates']),{k:D[f"{s['set']}_{k}"] for k in MS}) for s in J if f"{s['set']}_new" in D.files]
else:
    D=np.load(NF/'data/known.npz');L=[]
    for k,m,t in zip(D['keys'],D['mission'],D['true']):
        if f'{k}|single|new' in D.files:L.append((str(k),int(m),str(k),0,int(t),D[f'{k}|single|new'].shape[-1],{a:D[f'{k}|single|{a}'] for a in MS}))
for key,m,st,eva,t,nc,T in L:
    n=len(T['new']);r=dict(set=key,mission=m,station=st,eva=eva,photographs=n,places=nc);rng=np.random.default_rng([880000,int(key) if key.isdigit() else sum(map(ord,key))]);pick=[np.arange(n)] if n<=6 else [np.sort(rng.choice(n,6,replace=False)) for _ in range(200)]
    for k in MS:
        X=torch.as_tensor(T[k],device=dev);r[f'one_{k}']=np.mean([best(total(X[i:i+1],k))==t for i in range(n)]);S=[total(X[i],k) for i in pick];r[f'six_{k}']=np.mean([best(s)==t for s in S]);r[f'bits_{k}']=np.mean([loss(s,len(i),k,t) for s,i in zip(S,pick)]);A=total(X,k);r[f'all_{k}']=int(best(A)==t);r[f'allbits_{k}']=loss(A,n,k,t)
    rows.append(r)
with open(NF/f'{MODE}.csv','w',newline='') as f:w=csv.DictWriter(f,rows[0].keys());w.writeheader();[w.writerow({k:(round(float(v),4) if isinstance(v,(float,np.floating)) else v) for k,v in r.items()}) for r in rows]
a={k:np.array([r[k] for r in rows]) for k in rows[0]};c=np.array([f'{m} {s}' for m,s in zip(a['mission'],a['station'])]);big=a['photographs']>=3
for name,k in (('all missions',big),('Apollo 11, 12, 14',big&(a['mission']<15)),('Apollo 15 to 17',big&(a['mission']>=15))):
    if not k.any():continue
    print(f"\n{name}: {k.sum()} sets at {len(np.unique(c[k]))} stations, {a['photographs'][k].sum()} photographs")
    for q in ('one','six','all','bits','allbits'):
        print('  %-8s'%q,' '.join('%s %.3f'%(m,a[f'{q}_{m}'][k].mean())+(' (%d)'%a[f'{q}_{m}'][k].sum() if q=='all' else '') for m in MS),end='')
        for m in ('old','plain'):d=(a[f'{q}_new']-a[f'{q}_{m}'])[k].astype(float);lo,hi=boot(d,c[k]);print('  | new - %s %+.3f [%+.3f, %+.3f] p %.4f'%(m,d.mean(),lo,hi,flips(d if 'bits' not in q else -d,c[k])),end='')
        print()
