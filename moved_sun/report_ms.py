"""Tables of the tests.   python report_ms.py      reads data/cases_*.csv, writes report.txt, summary.csv, paired.csv
Intervals: 95%, 20,000 resamples of the stations within blocks (simulation), of the stations with their sets (known film) or of the sets (fresh film)."""
import csv
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;rng=np.random.default_rng(12);L=[];SUM=[];PAIR=[]
NAME={'terrain':'terrain, sky rule','old':'Galatea2 as it was','suggested':'networks of the last study, refitted','new':'chosen: Galatea2 and two new networks','two':'the two new networks alone','refitted':'the chosen networks, refitted'}
def say(s):print(s);L.append(s)
def boot(d,unit,strata,N=20000):
    d,unit,strata=np.asarray(d,float),np.asarray(unit),np.asarray(strata);a=np.zeros(N);b=np.zeros(N)
    for s in np.unique(strata):
        U=[np.flatnonzero((unit==u)&(strata==s)) for u in np.unique(unit[strata==s])];q=np.array([d[u].sum() for u in U]);n=np.array([len(u) for u in U]);i=rng.integers(0,len(U),(N,len(U)));a+=q[i].sum(1);b+=n[i].sum(1)
    return np.percentile(a/b,[2.5,97.5])
def part(title,R,unit,strata,key):
    if not R:return
    say(f'{title}: {len(R)} visits');M=[m for m in NAME if 'hit '+m in R[0]];v=lambda c:np.array([float(r[c]) for r in R]);u=[unit(r) for r in R];s=[strata(r) for r in R]
    for m in M:
        h=v('hit '+m);b=v('bits '+m);i=v('hit images '+m).mean()*100 if m!='terrain' else np.nan;lo,hi=100*boot(h,u,s);say('   %-40s %5.1f%% (%.1f to %.1f)  %.2f bits   photographs alone %s'%(NAME[m],100*h.mean(),lo,hi,b.mean(),'%.1f%%'%i if m!='terrain' else ''));SUM.append(dict(**key,method=m,visits=len(R),share=round(100*h.mean(),2),low=round(lo,2),high=round(hi,2),bits=round(b.mean(),3),photographs_alone=round(i,2)))
    for a,b in (('new','old'),('two','old'),('suggested','old'),('refitted','old'),('new','terrain')):
        o=[]
        for q,k in (('hit',100),('bits',1),('hit images',100)):
            if q=='hit images' and 'terrain' in (a,b):continue
            d=v(f'{q} {a}')-v(f'{q} {b}');lo,hi=k*boot(d,u,s);o.append(('points','bits','points, photographs alone')[('hit','bits','hit images').index(q)]+' %+.*f (%+.*f to %+.*f)'%(x:=1+(k==1),k*d.mean(),x,lo,x,hi));PAIR.append(dict(**key,a=a,b=b,measure=q,difference=round(k*d.mean(),3),low=round(lo,3),high=round(hi,3)))
        say('      %s less %s: '%(a,b)+'; '.join(o))
def rd(n):
    p=H/f'data/cases_{n}.csv';return list(csv.DictReader(open(p))) if p.exists() else []
st=lambda r:r['place'];bl=lambda r:r['block']
for s,t in (('turned','New Artemis stations, Sun turned by at least 30 degrees'),('natural','New Artemis stations, Suns as in the earlier studies')):
    for m in ('documents','panorama'):
        A=rd(f'{s}_{m}')
        for k in ('clean','mix'):
            for w in ('six','all','three','one'):
                for l in ('all','half','gone'):part(f'{t}, {m}, {"as rendered" if k=="clean" else "changed look"}, {w} photographs, old photographs {dict(all="at every place",half="at a random half",gone="everywhere but at the right place")[l]}',[r for r in A if (r['kind'],r['photographs'],r['old_photographs'])==(k,w,l)],st,bl,dict(set=s,mode=m,kind=k,photographs=w,old_photographs=l))
A=rd('natural_documents')
for lo,hi in ((0,30),(30,181)):part(f'New Artemis stations, Suns as in the earlier studies, documents, six photographs, Sun turned by {lo} to {min(hi,180)} degrees',[r for r in A if (r['photographs'],r['old_photographs'])==('six','all') and lo<=float(r['turn'])<hi],st,bl,dict(set='natural',mode='documents',kind=f'turn {lo} to {min(hi,180)}',photographs='six',old_photographs='all'))
for m in ('documents','panorama'):
    A=rd(f'film_{m}')
    for w in ('six','all','three','one'):part(f'Known Apollo film, {m}, {w} photographs',[r for r in A if (r['photographs'],r['old_photographs'])==(w,'all')],lambda r:r['where'],lambda r:'',dict(set='film',mode=m,kind='clean',photographs=w,old_photographs='all'))
A=rd('fresh_documents')
for w in ('six','all'):
    part(f'Apollo sets of the study before the last, at stations, {w} photographs',[r for r in A if (r['photographs'],r['old_photographs'])==(w,'all') and int(r['place'])>=0],lambda r:r['where'],lambda r:'',dict(set='fresh',mode='documents',kind='clean',photographs=w,old_photographs='all'))
    R=[r for r in A if (r['photographs'],r['old_photographs'])==(w,'all') and int(r['place'])<0]
    if R:say(f'   between two stations, {len(R)} sets, chance given to one of the known stations: '+', '.join('%s %.0f%%'%(NAME[m],100-100*np.mean([float(r["elsewhere "+m]) for r in R])) for m in NAME if m!='terrain'))
(H/'report.txt').write_text('\n'.join(L)+'\n')
for f,R in (('summary.csv',SUM),('paired.csv',PAIR)):
    with open(H/f,'w',newline='') as h:o=csv.DictWriter(h,R[0]);o.writeheader();o.writerows(R)
