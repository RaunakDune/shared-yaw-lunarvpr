"""Tables of the tests.   python report_pl.py NEW OLD PUBLISHED [CONTROL TWIN]      reads data/fresh_cases.csv, data/test_*.npz, writes report.txt, summary.csv, paired.csv
Intervals: 10,000 bootstrap samples of places."""
import sys,csv,numpy as np
from pathlib import Path
from collections import defaultdict
H=Path(__file__).resolve().parent;NEW,OLD,PUB=sys.argv[1:4];CT=sys.argv[4:6];rng=np.random.default_rng(12);L=[];SUM=[];PAIR=[]
def say(*a):s=' '.join(map(str,a));print(s);L.append(s)
rows=[r for r in csv.DictReader(open(H/'data/fresh_cases.csv'))];nets=sorted({r['net'] for r in rows})
def table(test,key='right'):
    """net -> {(cluster, stratum): list of hits}. Cluster: position, or piece of the route. Stratum: setting or pair of drives."""
    out=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r['test']==test and int(r['right'])>=0:out[r['net']][int(r['case'])//(1 if test=='traverse' else 4),(r['new'],r['old'])].append(int(r[key]))
    return out
def boot(T,test):
    """Mean over strata of the share of hits, resampling clusters. T: list of tables; returns point and samples for each."""
    C=sorted({k[0] for k in T[0]});S=sorted({k[1] for k in T[0]});n=np.array([[len(T[0].get((c,s),[])) for s in S] for c in C]);h=[np.array([[sum(t.get((c,s),[])) for s in S] for c in C]) for t in T];w=rng.multinomial(len(C),np.ones(len(C))/len(C),10000);den=w@n;return [((x.sum(0)/n.sum(0)).mean(),np.nanmean(np.where(den>0,(w@x)/np.maximum(den,1),np.nan),1)) for x in h],int(n.sum()),len(C)
ci=lambda b:np.percentile(b,[2.5,97.5])
def show(test,key,label):
    t=table(test,key);N=[n for n in nets if n in t];r,n,c=boot([t[x] for x in N],test);say(f'{label}: {n} visits, {c} places');R=dict(zip(N,r))
    for x in N:say('   %-12s %5.1f%% (%.1f to %.1f)'%(x,100*R[x][0],*100*ci(R[x][1])));SUM.append(dict(test=test,measure=key,net=x,n=n,places=c,share=round(100*R[x][0],2),low=round(100*ci(R[x][1])[0],2),high=round(100*ci(R[x][1])[1],2)))
    for a,b in ((NEW,OLD),(NEW,PUB),(OLD,PUB),*([CT[::-1]] if len(CT)==2 else [])):
        if a in R and b in R:d=R[a][1]-R[b][1];say('   %s less %s: %+.1f points (%+.1f to %+.1f)'%(a,b,100*(R[a][0]-R[b][0]),*100*ci(d)));PAIR.append(dict(test=test,measure=key,a=a,b=b,points=round(100*(R[a][0]-R[b][0]),2),low=round(100*ci(d)[0],2),high=round(100*ci(d)[1],2)))
    return R
gone=sum(int(r['right'])<0 for r in rows if r['net']==nets[0] and r['test']=='luna');say('LunaPolaris visits without a right old picture, left out:',gone)
show('traverse','right','POLAR Traverse, other lamp, right place of eleven, guessing 9%');show('traverse','near','POLAR Traverse, at most 1 m off');show('luna','right','LunaPolaris, other light, ground alone, right within 0.5 m and 30 degrees');show('whole','right','LunaPolaris, whole picture with the walls')
for lay,name in enumerate(('craters only','small rocks','large rocks')):
    S={str(x+lay) for x in (1,4,7)}
    for n in nets:say('      ground alone, %s, %-12s %5.1f%%'%(name,n,100*np.mean([np.mean([int(r['right']) for r in rows if r['test']=='luna' and r['net']==n and r['new']==a and r['old']==b and int(r['right'])>=0]) for a in S for b in S if a!=b])))
g=[r for r in rows if r['net']==nets[0] and r['test'] in ('luna',) and int(r['right'])>=0];say('   guessing: %.1f%%, right old pictures for a new one: %.1f of %.0f on average'%(100*np.mean([int(r['rights'])/int(r['candidates']) for r in g]),np.mean([int(r['rights']) for r in g]),np.mean([int(r['candidates']) for r in g])))
Z={p.stem[5:]:np.load(p) for p in sorted((H/'data').glob('test_*.npz'))}
def sims(kind,label,f):
    X={n:np.array(f(z)) for n,z in Z.items()};k=len(next(iter(X.values())));w=rng.integers(0,k,(10000,k));say(f'{label}: {k} {"groups" if kind[:4]=="near" else "stations"}')
    for n,x in X.items():b=x[w].mean(1);say('   %-12s %5.1f%% (%.1f to %.1f)'%(n,100*x.mean(),*100*ci(b)));SUM.append(dict(test=kind,measure='right',net=n,n=k,places=k,share=round(100*x.mean(),2),low=round(100*ci(b)[0],2),high=round(100*ci(b)[1],2)))
    for a,b in ((NEW,OLD),(NEW,PUB),(OLD,PUB),*([CT[::-1]] if len(CT)==2 else [])):
        if a in X and b in X:d=(X[a]-X[b])[w].mean(1);say('   %s less %s: %+.1f points (%+.1f to %+.1f)'%(a,b,100*(X[a]-X[b]).mean(),*100*ci(d)));PAIR.append(dict(test=kind,measure='right',a=a,b=b,points=round(100*(X[a]-X[b]).mean(),2),low=round(100*ci(d)[0],2),high=round(100*ci(d)[1],2)))
gr=lambda z:sorted({int(k.split('_')[1]) for k in z.files if k.startswith('near')})
sims('near light','New near ground, lamp moved, same camera place',lambda z:[z[f'near_{g}_light'].mean() for g in gr(z)]);sims('near side','New near ground, camera moved by 80 degrees',lambda z:[z[f'near_{g}_side'].mean() for g in gr(z)])
for m in ('documents','panorama'):
    for i,n in enumerate(('six photographs','all photographs')):sims(f'{m} {n}',f'Artemis stations, {m}, {n}, images alone',lambda z:[z[k][i] for k in sorted(z.files) if k.startswith(m)])
(H/'report.txt').write_text('\n'.join(L)+'\n')
for f,R in (('summary.csv',SUM),('paired.csv',PAIR)):
    with open(H/f,'w',newline='') as h:o=csv.DictWriter(h,R[0]);o.writeheader();o.writerows(R)
