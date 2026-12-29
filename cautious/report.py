"""Tables of the tests.   python report.py state | polar | known | film | fresh | lab      reads data/cases_*.csv, writes *_summary.csv
Hits are counts of correct first choices, bits are mean log losses. Intervals: 95%, 20,000 resamples of the stations within blocks (simulation), of the sets (known film), of the stops and ways (fresh film) or of the terrains (laboratory)."""
import sys,csv
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;MODE=sys.argv[1];rng=np.random.default_rng(12);out=[]
rd=lambda n:list(csv.DictReader(open(H/f'data/cases_{n}.csv')))
def boot(d,unit,strata=None,N=20000):
    """Interval of the mean of d when whole units are drawn again, within strata if given."""
    d=np.asarray(d,float);unit=np.asarray(unit);strata=np.zeros(len(d)) if strata is None else np.asarray(strata);a=np.zeros(N);b=np.zeros(N)
    for s in np.unique(strata):
        U=[np.flatnonzero((unit==u)&(strata==s)) for u in np.unique(unit[strata==s])];q=np.array([d[u].sum() for u in U]);n=np.array([len(u) for u in U]);i=rng.integers(0,len(U),(N,len(U)));a+=q[i].sum(1);b+=n[i].sum(1)
    return np.percentile(a/b,[2.5,97.5])
def line(name,R,unit,strata,cols,pairs,scale):
    n=len(R);v=lambda c:np.array([float(r[c]) for r in R]);s='%-58s n %3d '%(name,n);e=dict(part=name,cases=n)
    for c in cols:x=v(c).sum() if c.startswith('hit') else v(c).mean();e[c]=round(float(x),3);s+=f'  {c} %.{1 if c.startswith("hit") else 2}f'%x
    print(s)
    for a,b in pairs:
        d=v(a)-v(b);k=100 if a.startswith('hit') else 1;lo,hi=boot(d,unit,strata)*k;u='points' if k==100 else '';print('      %s less %s: %+.2f [%.2f, %.2f] %s'%(a,b,d.mean()*k,lo,hi,u));e[f'{a} less {b}']='%.2f [%.2f, %.2f]'%(d.mean()*k,lo,hi)
    out.append(e)
def two(name,A,B,ua,ub,sa=None,sb=None,old='open bits old',new='open bits new',N=20000):
    """One of the photographed places or elsewhere. A: visits to a place with old photographs, B: to one without. Both count half."""
    f=lambda R,c:np.array([float(r[c]) for r in R]);z=.5*np.mean([1+np.log2(int(r['albums'])) for r in A])+.5;v=[[f(R,c).mean() for c in (old,new)] for R in (A,B)];m=np.mean(v,0);d=[]
    for R,u,s_ in ((A,ua,sa),(B,ub,sb)):
        q=f(R,new)-f(R,old);u=np.asarray(u);s_=np.zeros(len(q)) if s_ is None else np.asarray(s_);a=np.zeros(N);b=np.zeros(N)
        for k in np.unique(s_):
            U=[np.flatnonzero((u==x)&(s_==k)) for x in np.unique(u[s_==k])];w=np.array([q[x].sum() for x in U]);n=np.array([len(x) for x in U]);i=rng.integers(0,len(U),(N,len(U)));a+=w[i].sum(1);b+=n[i].sum(1)
        d.append(a/b)
    lo,hi=np.percentile(np.mean(d,0),[2.5,97.5]);print('%-58s n %d and %d   with old photographs: old %.2f new %.2f   without: old %.2f new %.2f   both: old %.2f new %.2f silence %.2f   new less old %+.2f [%.2f, %.2f]'%(name,len(A),len(B),*v[0],*v[1],*m,z,m[1]-m[0],lo,hi));out.append(dict(part='open: '+name,cases=len(A)+len(B),**{'open with old':round(v[0][0],3),'open with new':round(v[0][1],3),'open without old':round(v[1][0],3),'open without new':round(v[1][1],3),'open both old':round(m[0],3),'open both new':round(m[1],3),'silence':round(z,3),'open new less old':'%.2f [%.2f, %.2f]'%(m[1]-m[0],lo,hi)}))
S=('terrain','old images','new images','Galatea2','new Galatea2');HP=[('hit new Galatea2','hit Galatea2'),('hit new Galatea2','hit terrain'),('bits new Galatea2','bits Galatea2'),('bits new images','bits old images')]
if MODE in ('polar','known','state'):
    T={'polar':'polar','known':'test','state':'calibrate'}[MODE]
    for m in ('documents','panorama'):
        A=rd(f'{T}_{m}')
        for kind in ('clean','mix'):
            for w in ('one','three','six','all'):
                for l in ('all','half','gone'):
                    R=[r for r in A if (r['kind'],r['photographs'],r['old_photographs'])==(kind,w,l)]
                    if R:line(f'{MODE} {m}, {kind}, {w}, old photographs {l}',R,[r['place'] for r in R],[r['block'] for r in R],[f'{q} {k}' for k in S for q in ('hit','bits')]+[],HP if w in ('six','all') else [],1)
                R=lambda l:[r for r in A if (r['kind'],r['photographs'],r['old_photographs'])==(kind,w,l)]
                if R('all'):two(f'{MODE} {m}, {kind}, {w}',R('all'),R('gone'),*([r['place'] for r in R(l)] for l in ('all','gone')),*([r['block'] for r in R(l)] for l in ('all','gone')))
if MODE=='film':
    for m in ('documents','panorama'):
        A=rd(f'film_{m}')
        for w in ('one','three','six','all'):
            for l in ('all','gone'):
                R=[r for r in A if (r['photographs'],r['old_photographs'])==(w,l)]
                if R:line(f'known film {m}, {w}, old photographs {l}',R,range(len(R)),None,[f'{q} {k}' for k in S for q in ('hit','bits')]+['elsewhere old','elsewhere new'],HP,1)
            P=[r for r in A if r['photographs']==w and int(r['seen'])];Z=[r for r in A if r['photographs']==w and not int(r['seen'])]
            if P:two(f'known film {m}, {w}',P,Z,[r['where']+r['block'] for r in P],[r['where']+r['block'] for r in Z])
if MODE=='fresh':
    import json;near={(s['mission'],s['station']):s.get('near',0) for s in json.loads((H/'fresh/used.json').read_text())};A=[r for r in rd('fresh_documents')];key=lambda r:(int(r['where'].split()[0]),' '.join(r['where'].split()[1:]))
    for w in ('one','three','six','all'):
        P=[r for r in A if r['photographs']==w and r['old_photographs']=='all'];st=[r for r in P if int(r['place'])>=0];way=[r for r in P if int(r['place'])<0];far=[r for r in way if near[key(r)]>=150];o=['open bits old','open bits new','elsewhere old','elsewhere new'];k_=lambda R:[r['where'] for r in R]
        line(f'at stations, {w}',st,k_(st),None,[f'{q} {k}' for k in S for q in ('hit','bits')]+o,HP,1)
        for n,W in (('at least 150 m from a station',far),('all ways',way)):line(f'on the way, {n}, {w}',W,k_(W),None,o,[('open bits new','open bits old')],1);a=[r for r in st if int(r['seen'])];b=[r for r in st if not int(r['seen'])]+W;two(f'fresh film, {n}, {w}',a,b,k_(a),k_(b))
if MODE=='lab':
    A=rd('lab')
    for t in ('light','side'):
        for w in ('one','three','six'):R=[r for r in A if (r['test'],r['photographs'])==(t,w)];line(f'laboratory, other {t}, {w}',R,[r['place'] for r in R],None,['hit old','bits old','bits new','open old','open new','gone old','gone new','elsewhere old','elsewhere new','elsewhere gone old','elsewhere gone new'],[('bits new','bits old'),('open new','open old'),('gone new','gone old')],1);B=[dict(r,albums=12,x=r['open old'],y=r['open new']) for r in R];G=[dict(r,x=r['gone old'],y=r['gone new']) for r in R];u=[r['place'] for r in R];two(f'laboratory, other {t}, {w}',B,G,u,u,old='x',new='y')
F=sorted({k for e in out for k in e},key=lambda k:next(list(e).index(k) for e in out if k in e))
with open(H/f'{MODE}_summary.csv','w',newline='') as f:o=csv.DictWriter(f,F);o.writeheader();o.writerows(out)
