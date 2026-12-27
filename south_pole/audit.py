"""Independent checks after the test. NumPy and SciPy, no code shared with report.py.  python audit.py"""
import csv,json,hashlib
import numpy as np
from pathlib import Path
from scipy.special import softmax
from scipy.stats import binomtest
from scipy.optimize import minimize_scalar
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;D=HERE/'data';rows=lambda p:list(csv.DictReader(open(p)));C=json.loads((HERE/'config.json').read_text());O=C['output']
F=[l.split('  ') for l in (HERE/'freeze.sha256').read_text().splitlines()];assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for h,p in F);print('frozen files unchanged',len(F))
# 1 geography
B=json.loads((HERE/'blocks.json').read_text());use={};[use.setdefault('test' if v['split']=='test' else 'other',set()).add(v['region']) for v in B.values()];assert not use['test']&use['other'];cen={int(k):np.array(v) for k,v in json.loads((HERE/'centers.json').read_text()).items()};print('test regions',sorted(use['test']),'others',sorted(use['other']),'nearest centers %.1f km'%min(np.hypot(*(cen[a]-cen[b]))/1000 for a in use['test'] for b in use['other']))
site={b:np.load(D/f'sites{b}.npz')['sites']+cen[B[b]['region']] for b in B if (D/f'sites{b}.npz').exists()};t=np.concatenate([v for b,v in site.items() if B[b]['split']=='test']);o=np.concatenate([v for b,v in site.items() if B[b]['split']!='test']);print('nearest test station to any station of another split %.1f km'%(np.hypot(*(t[:,None]-o[None]).transpose(2,0,1)).min()/1000),len(t),'test stations')
v=lambda c:(lambda a,b:np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]))(*np.deg2rad(c[1:]));old=[r['center'] for f in ('flat_sites','sun_heading') for r in json.loads((ROOT/f/'regions.json').read_text()).values()];new=[r['center'] for r in json.loads((HERE/'regions.json').read_text()).values()];print('mare: nearest test region to any earlier region %.0f km'%min(1737.4*np.arccos(np.clip(v(a)@v(b),-1,1)) for a in new for b in old))
# 2 output scale
for f,kind in (('dev_cal','polar'),('dev_marecal','mare')):
    c=np.load(D/f'{f}.npz')
    for key,b in O.items():
        k0,m,w=key.split(' ')
        if k0!=kind or m=='soft':continue
        k=(c['method']==m)&(c['views']==w)&(c['links']=='sparse');z,y=c['score'][k],c['site'][k].astype(int);g=lambda t:-np.log2(softmax(np.exp(t)*z,1)[np.arange(len(y)),y]).mean();r=min((minimize_scalar(g,bounds=u,method='bounded') for u in ((-4,-1),(-1,1.6))),key=lambda r:r.fun);assert g(np.log(b))<r.fun+.003,(key,g(np.log(b)),r.fun)
print('output multipliers within 0.003 bits of the optimum',len(O)-1)
# 3 every simulated decision
N=dict(geo='true skyline, no Sun',geosun='true skyline, Sun heading of the last study',lit='skyline and lit edge, no Sun heading',full='skyline, lit edge and Sun heading',nobend='as before without a bend',true='skyline, lit edge and true headings',soft='soft solver',none='no Sun',frozen='Sun heading of the last study',self='new Sun heading with unknown bend',oracle='new Sun heading, bend known',selfold='network of the last study with unknown bend')
rng=np.random.default_rng(9);ties=0
def one(z,y,b):
    global ties
    p=softmax(np.asarray(z,float)*b);t=np.sort(z)[::-1];ties+=t[0]-t[1]<=1e-9*max(1,abs(t[0]));return int(z[y]==t[0]>t[1]),float(-np.log2(p[y])),float(((p-np.eye(len(p))[y])**2).sum()),float(p.max())
def pair(G,K,reg,a,b,what):
    A,Bb=(np.array([G[(*k,*c)][:2] for k in K]) for c in (a,b));h=A[:,0]-Bb[:,0];x=A[:,1]-Bb[:,1];W,L=int((h>0).sum()),int((h<0).sum());I=np.concatenate([rng.choice(np.flatnonzero(reg==r),(10000,(reg==r).sum())) for r in np.unique(reg)],1);ci=lambda u:np.percentile(u[I].mean(1),[2.5,97.5]);print(what,a,'against',b,'%d and %d of %d, corrected %d broken %d, exact sign test p %.2g, %+.1f points (%+.1f to %+.1f), %+.3f bits (%+.3f to %+.3f)'%(A[:,0].sum(),Bb[:,0].sum(),len(K),W,L,binomtest(W,W+L).pvalue if W+L else 1,100*h.mean(),*100*ci(h),x.mean(),*ci(x)))
G={};P={(r['block'],r['site'],r['links'],r['views'],r['method']):r for r in rows(HERE/'polar_decisions.csv')};n=0;Q0=json.loads((ROOT/'flat_sites/config.json').read_text())['settings']
for i in (1,2):
    d=np.load(D/f'dev_test{i}.npz');q=json.loads(str(d['q']));assert np.isfinite(d['score']).all() and all(q[k]==v for k,v in {**Q0,**C['settings']}.items())
    for i in range(len(d['site'])):
        b,j,l,w,m=str(d['block'][i]),int(d['site'][i]),{'clean':'as found','sparse':'sparse'}[str(d['links'][i])],str(d['views'][i]),str(d['method'][i]);assert B[b]['split']=='test';u=one(d['score'][i],j,O[f'polar {m} {w}']);r=P[b,str(j),l,w,N[m]];assert u[0]==int(r['hit']) and abs(u[1]-float(r['bits']))<1e-6 and abs(u[2]-float(r['brier']))<1e-6;G[int(b),j,l,w,m]=u;n+=1
s=np.load(D/'baseline_test.npz');k=list(s['method']).index('soft_off')
for i in range(len(s['site'])):b,j=int(s['region'][i]),int(s['site'][i]);u=one(s['z'][i][k],j,O['polar soft six']);r=P[str(b),str(j),'as found','six',N['soft']];assert u[0]==int(r['hit']) and abs(u[1]-float(r['bits']))<1e-6;G[b,j,'as found','six','soft']=u;n+=1
assert n==len(P);K=sorted({k[:2] for k in G});reg=np.array([B[str(k[0])]['region'] for k in K]);print('polar decisions recomputed',n,'ties',ties,'panoramas',len(K),'every method on every panorama',n==len(K)*25)
for a,b in ((('sparse','six','full'),('sparse','six','geosun')),(('as found','six','full'),('as found','six','soft')),(('sparse','six','lit'),('sparse','six','geo')),(('sparse','six','full'),('sparse','six','lit')),(('sparse','all','full'),('sparse','all','geosun')),(('sparse','six','true'),('sparse','six','full'))):pair(G,K,reg,a,b,'polar')
for m in ('geosun','full'):
    for w in ('all','six'):x=[G[(*k,'sparse',w,m)] for k in K];print(m,w,'above 90%% confidence: %d right of %d'%(sum(u[0] for u in x if u[3]>.9),sum(u[3]>.9 for u in x)))
H={};ties=0;P={(r['headings'],r['block'],r['site'],r['links'],r['views'],r['method']):r for r in rows(HERE/'mare_decisions.csv')};n=0
for bent in (1,0):
    d=np.load(D/f'dev_mare{bent}.npz')
    for i in range(len(d['site'])):b,j,l,w,m=str(d['block'][i]),int(d['site'][i]),{'full':'as found','sparse':'sparse'}[str(d['links'][i])],str(d['views'][i]),str(d['method'][i]);h='bent' if bent else 'as they are';u=one(d['score'][i],j,O[f'mare {m} {w}']);r=P[h,b,str(j),l,w,N[m]];assert u[0]==int(r['hit']) and abs(u[1]-float(r['bits']))<1e-6;H[int(b),j,h,l,w,m]=u;n+=1
assert n==len(P);K=sorted({k[:2] for k in H});reg=np.array([k[0] for k in K]);print('mare decisions recomputed',n,'ties',ties,'panoramas',len(K))
for a,b in ((('bent','sparse','all','self'),('bent','sparse','all','frozen')),(('bent','sparse','six','self'),('bent','sparse','six','frozen')),(('as they are','sparse','all','self'),('as they are','sparse','all','frozen'))):pair(H,K,reg,a,b,'mare')
# 4 Chang'e 3
c=rows(HERE/'ce3.csv');w=rows(HERE/'ce3_wide.csv')
for l in ('full','sparse'):
    for vw in ('all','six'):print("Chang'e 3",l,vw,{m:'%d of 8, ranks among 11 %s, among 201 %s'%(sum(int(r['rank'])==1 for r in c if (r['links'],r['views'],r['method'])==(l,vw,m)),[1+sum(float(r[f'score{k}'])>=float(r['score0']) for k in range(1,11)) for r in c if (r['links'],r['views'],r['method'])==(l,vw,m)],[int(r['rank']) for r in w if (r['links'],r['views'],r['method'])==(l,vw,m)]) for m in ('none','frozen','new')})
h=rows(HERE/'ce3_headings.csv');e=lambda k,q:np.median([abs(float(r[k])) for r in h if q(r)])
for part in ('rover','lander'):print("Chang'e 3",part,'median heading error: last study %.1f, new %.1f, new with bend %.1f'%tuple(e(k,lambda r:r['name'].startswith(part)) for k in ('old_error','new_error','corrected_error')))
# 5 Chandrayaan-3, recounted from the stored scores
Z=np.load(D/'ch3/scores.npz');n=len(Z['names']);S=rows(HERE/'ch3_summary.csv')
for m,r in zip(('none','frozen','new'),S):
    t=lambda b:sum(Z[f'{m}|{i}|{b}'] for i in range(n));a=1+sum(t(0)[1:]>=t(0)[0]);w=1+sum(sum(t(b)[1:]>=t(b)[0]) for b in range(1,11));assert (a,w)==(int(r['rank_of_11']),int(r['rank_of_201']));print('Chandrayaan-3',m,'rank %d of 11, %d of 201'%(a,w))
# 6 controls
for f,what in (('dev_swap','photographs on the map of the other block, true place absent: the station with the same number wins'),('dev_flip','candidates in reverse order')):
    if (D/f'{f}.npz').exists():
        d=np.load(D/f'{f}.npz')
        for m in ('geosun','full'):
            k=d['method']==m;print(what,m,'%d of %d'%(d['hit'][k].sum(),k.sum()))
            if f=='dev_flip':q=np.concatenate([np.load(D/f'dev_test{i}.npz')['score'][(lambda e:(e['method']==m)&(e['links']=='sparse')&(e['views']=='six'))(np.load(D/f'dev_test{i}.npz'))] for i in (1,)]);print('   largest difference from the test scores %.3g'%abs(q-d['score'][k]).max())
