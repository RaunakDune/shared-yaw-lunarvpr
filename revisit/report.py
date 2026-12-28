"""Results on the test ground.   python report.py LABEL VIEWS FACTS PAIRS PUBLISHED OUT...      LABEL of the factors in config.json. Appends to test.csv and test_paired.csv, writes decisions_LABEL.csv
Ties count as misses. Intervals: 20,000 resamples of the stations within blocks. PUBLISHED: pairs of the untuned descriptor, - for none."""
import sys,csv
from fuse import *
lab,v,fa,pa,pub,F=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6:];c=json.loads((HERE/'config.json').read_text());BL=json.loads((HERE/'blocks.json').read_text());X,M,t,I=load(F,fa,pa,v,c['view']);n=len(t);D={(m,w):combine(X,M[w],m,c['output'][f'{m} {lab}']) for m in PARTS for w in LISTS if m!='terrain' or w=='all'}
if pub!='-':
    from heading import Images
    P=Images(fa,pub,v);o=[P.key.index(k) for k in I['key']];D['published','all']=P.free()[o]*50
hit={k:right(s,t).astype(float) for k,s in D.items()};bits={k:surprise(s,t) if k[0]!='published' else np.full(n,np.nan) for k,s in D.items()};b=np.array([k[0] for k in I['key']]);kind=np.array([BL[str(x)]['kind'] for x in b]);d=I['distance'];rng=np.random.default_rng(883000);IX=np.concatenate([np.flatnonzero(b==x)[rng.integers(0,(b==x).sum(),(20000,(b==x).sum()))] for x in np.unique(b)],1);ci=lambda x:np.percentile(x[IX].mean(1),[2.5,97.5]) if np.isfinite(x).all() else (np.nan,np.nan)
G={'all':np.ones(n,bool),**{f'ground {k}':kind==k for k in ('mare','rolling','polar')},**{f'Sun {k}':I['kind']==k for k in ('same','day','any')},**{f'{x} to {x+5} m':(d>=x)&(d<x+5) for x in (0,5,10,15)}};rows=[];pair=[];r_=lambda x,k=1:round(float(x),k) if np.isfinite(x) else ''
for (m,w),h in hit.items():
    for g,k in G.items():lo,hi=ci(h) if g=='all' else (np.nan,)*2;rows.append(dict(views=lab,old_photographs=w,method=m,group=g,places=int(k.sum()),correct=int(h[k].sum()),percent=r_(100*h[k].mean()),low=r_(100*lo),high=r_(100*hi),bits=r_(bits[m,w][k].mean(),3)))
for w in LISTS:
    for x,y in (('separate','terrain'),('separate','images'),('joint','separate'),('joint','terrain'),('joint','images'),('images','descriptor'),('images','published'),('images','terrain')):
        if y=='published' and (w!='all' or pub=='-'):continue
        u=(y,'all' if y in ('terrain','published') else w);e=hit[x,w]-hit[u];f=bits[x,w]-bits[u];p=dict(views=lab,old_photographs=w,method=x,against=y,points=r_(100*e.mean()),low=r_(100*ci(e)[0]),high=r_(100*ci(e)[1]),corrected=int((e>0).sum()),broken=int((e<0).sum()),bits=r_(f.mean(),3),bits_low=r_(ci(f)[0],3),bits_high=r_(ci(f)[1],3));pair.append(p)
pos=[]
for name,x in (('terrain',I['terrain']),('old camera',d),('joint',I['joint'])):
    for g,k in G.items():
        q=x[k];pos.append(dict(views=lab,estimate=name,group=g,places=int(k.sum()),median=r_(np.nanmedian(q)),within_2m=int((q<=2).sum()),within_5m=int((q<=5).sum()),within_10m=int((q<=10).sum()),**(dict(zip(('low','high'),(r_(z) for z in np.nanpercentile(np.nanmedian(x[IX],1),[2.5,97.5])))) if g=='all' else dict(low='',high=''))))
def write(name,L):
    p=HERE/name;new=not p.exists()
    with open(p,'a',newline='') as f:w=csv.DictWriter(f,L[0]);w.writeheader() if new else None;w.writerows(L)
write('test.csv',rows);write('test_paired.csv',pair);write('position.csv',pos);(HERE/f'decisions_{lab}.csv').unlink(missing_ok=True);write(f'decisions_{lab}.csv',[dict(block=k[0],station=k[1],ground=kind[i],distance=r_(d[i]),sun_change=str(I['kind'][i]),sun_elevation=r_(I['sun'][i]),groups=int(I['groups'][i]),**{f'{m} {w}':int(h[i]) for (m,w),h in hit.items()},position_terrain=r_(I['terrain'][i]),position_joint=r_(I['joint'][i])) for i,k in enumerate(I['key'])])
for L in (rows,pair,pos):print(*[' | '.join(f'{v}' for v in r.values()) for r in L],sep='\n');print()
