"""Tables from data/test_cases.csv and data/film_cases.csv.   python report.py test|film      writes test.csv and test_paired.csv, or film.csv, film_paired.csv and film_cases.csv
Hits of one case are the share of its draws in which the right place alone has the highest score. Intervals: 20,000 resamples, on simulation of the stations within blocks, on film of the stations with all their sets."""
import sys,csv,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;MODE=sys.argv[1];BL=json.loads((HERE/'blocks.json').read_text());R=list(csv.DictReader(open(HERE/f'data/{MODE}_cases.csv')));M=('terrain','terrain sky','earlier images','earlier both','images','both');NAME={'terrain':'terrain','terrain sky':'terrain, sky rule','earlier images':'earlier images','earlier both':'earlier pipeline','images':'new images','both':'Galatea2'};PAIRS=(('both','terrain'),('both','earlier both'),('both','terrain sky'),('both','images'),('images','earlier images'),('terrain sky','terrain'),('earlier both','terrain'))
def draws(c):
    """Function that returns the mean of a value over 20,000 resamples."""
    r=np.random.default_rng(887000)
    if MODE!='film':b=np.array([x.split()[0] for x in c]);k=np.concatenate([np.flatnonzero(b==q)[r.integers(0,(b==q).sum(),(20000,(b==q).sum()))] for q in np.unique(b)],1);return lambda v:v[k].mean(1)
    u,i=np.unique(c,return_inverse=True);k=r.integers(0,len(u),(20000,len(u)));n=np.bincount(i);return lambda v:np.bincount(i,v)[k].sum(1)/n[k].sum(1)
def groups(rows):
    n=len(rows);a=lambda k:np.array([r[k] for r in rows]);G={'all':np.ones(n,bool)}
    if MODE!='film':
        kind=np.array([BL[r['block']]['kind'] for r in rows]);d=a('distance').astype(float);G.update({f'ground {k}':kind==k for k in ('mare','rolling','polar')});G.update({f'Sun {k}':a('change')==k for k in ('same','day','any')});G.update({f'{x} to {x+10} m':(d>=x)&(d<x+10) for x in (0,10)})
    else:s=a('seen')=='1';G.update({'station has old panoramas':s,'station has none':~s});G.update({f'Apollo {m}':np.array([w.split()[0]==str(m) for w in a('where')]) for m in (12,14,15,16,17)})
    return G
out=[];pair=[];f1=lambda x,k=1:round(float(x),k)
for kind in ('documents','panorama'):
    for w in ('one','three','six','all'):
        for l in ('all','half','gone'):
            rows=[r for r in R if (r['kind'],r['photographs'],r['old_photographs'])==(kind,w,l)]
            if not rows:continue
            H={m:np.array([float(r['hit '+m]) for r in rows]) for m in M};B={m:np.array([float(r['bits '+m]) for r in rows]) for m in M};bo=draws(np.array([r['where'] for r in rows]));ci=lambda v:np.percentile(bo(v),[2.5,97.5])
            for g,k in groups(rows).items():
                if k.any():
                    for m in M:lo,hi=ci(H[m])*100 if g=='all' else (np.nan,)*2;out.append(dict(new=kind,photographs=w,old_photographs=l,group=g,method=NAME[m],cases=int(k.sum()),correct=f1(H[m][k].sum()),percent=f1(100*H[m][k].mean()),low='' if g!='all' else f1(lo),high='' if g!='all' else f1(hi),bits=f1(B[m][k].mean(),3)))
            for x,y in PAIRS:e=H[x]-H[y];q=B[x]-B[y];lo,hi=ci(e)*100;a,b=ci(q);pair.append(dict(new=kind,photographs=w,old_photographs=l,method=NAME[x],against=NAME[y],cases=len(e),points=f1(100*e.mean()),low=f1(lo),high=f1(hi),bits=f1(q.mean(),3),bits_low=f1(a,3),bits_high=f1(b,3)))
for name,L in ((f'{MODE}.csv',out),(f'{MODE}_paired.csv',pair)):
    with open(HERE/name,'w',newline='') as f:o=csv.DictWriter(f,L[0]);o.writeheader();o.writerows(L)
if MODE=='film':
    L=[{k:v for k,v in r.items() if not k.startswith('bits') and k not in ('old_photographs','change','distance')} for r in R if r['photographs'] in ('six','all')]
    with open(HERE/'film_cases.csv','w',newline='') as f:o=csv.DictWriter(f,L[0]);o.writeheader();o.writerows(L)
for kind in ('documents','panorama'):
    for w in ('six','all'):
        for l in ('all','half','gone'):
            q=[r for r in out if (r['new'],r['photographs'],r['old_photographs'],r['group'])==(kind,w,l,'all')]
            if q:print(f"{kind}, {w} photographs, old photographs: {l}, {q[0]['cases']} cases |",' | '.join(f"{r['method']} {r['correct']} ({r['percent']}%) {r['bits']}" for r in q));[print('      %s less %s %+.1f (%.1f to %.1f)'%tuple(r[k] for k in ('method','against','points','low','high'))) for r in pair if (r['new'],r['photographs'],r['old_photographs'])==(kind,w,l)]
