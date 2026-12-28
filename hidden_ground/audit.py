"""Independent checks after the test. NumPy and SciPy, no code shared with report.py.  python audit.py"""
import csv,json,hashlib
import numpy as np
from pathlib import Path
from scipy.special import softmax
from scipy.stats import binomtest
from scipy.optimize import minimize_scalar
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;D=HERE/'data';rows=lambda p:list(csv.DictReader(open(p)));C=json.loads((HERE/'config.json').read_text());O=C['output'];B=json.loads((HERE/'blocks.json').read_text())
F=[l.split('  ') for l in (HERE/'freeze.sha256').read_text().splitlines()];assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for h,p in F);print('frozen files unchanged',len(F))
# 1 geography
v=lambda c:(lambda a,b:np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]))(*np.deg2rad(c[1:]));old=[r['center'] for f in ('flat_sites','sun_heading','south_pole') for r in json.loads((ROOT/f/'regions.json').read_text()).values()]+[b['center'] for b in B.values() if 'center' in b and b['split']!='test'];new=[b['center'] for b in B.values() if 'center' in b and b['split']=='test'];print('nearest flat test place to any earlier place %.0f km'%min(1737.4*np.arccos(np.clip(v(a)@v(b),-1,1)) for a in new for b in old))
use={};[use.setdefault('test' if b['split']=='test' else 'other',set()).add(b['region']) for b in B.values() if 'region' in b];assert not use['test']&use['other'];cen={int(k):np.array(c) for k,c in json.loads((ROOT/'south_pole/centers.json').read_text()).items()};site={}
for k,b in B.items():
    if 'region' in b:
        for s in ('turn','stand'):
            f=D/s/f'sites{k}.npz'
            if f.exists():site[k,s]=np.load(f)['sites']+cen[b['region']]
t=np.concatenate([s for (k,_),s in site.items() if B[k]['split']=='test']);o=np.concatenate([s for (k,_),s in site.items() if B[k]['split']!='test']);print('polar test regions',sorted(use['test']),'others',sorted(use['other']),'nearest test station to one of another split %.1f km'%(np.hypot(*(t[:,None]-o[None]).transpose(2,0,1)).min()/1000))
# 2 output scale
def scaled(kind,d):return d['score']/(np.sqrt(d['frames'])[:,None] if kind=='drive' else 1.)
for kind in ('drive','turn'):
    for f,ren in ((f'dev_cal_{kind}',None),(f'dev_cal_{kind}_plain','plain')):
        c=np.load(D/f'{f}.npz');Z=scaled(kind,c)
        for m in set(c['method']):
            for w in set(c['views']):
                k=(c['method']==m)&(c['views']==w);z,y=Z[k],c['site'][k].astype(int);b=O[f'{kind} {ren or m} {w}'];g=lambda t:-np.log2(softmax(np.exp(t)*z,1)[np.arange(len(y)),y]).mean();r=min((minimize_scalar(g,bounds=u,method='bounded') for u in ((-4,-1),(-1,3))),key=lambda r:r.fun);assert g(np.log(b))<r.fun+.003,(kind,m,w,g(np.log(b)),r.fun)
print('output multipliers within 0.003 bits of the optimum')
# 3 every simulated decision
N=dict(old='matcher of the last study',oldnone='matcher of the last study, no Sun heading',plain='new matcher without missing relief',none='missing relief, no Sun heading',rise='missing relief, bend up to 30 degrees',new='missing relief, bend up to 57 degrees',true='missing relief, true headings',soft='soft solver');OLD=json.loads((ROOT/'south_pole/config.json').read_text())['output'];rng=np.random.default_rng(9);ties=n=0;G={};R={(r['test'],r['block'],r['site'],r['links'],r['views'],r['method']):r for r in rows(HERE/'decisions.csv')}
def one(z,y,b):
    global ties
    p=softmax(np.asarray(z,float)*b);t=np.sort(z)[::-1];ties+=t[0]-t[1]<=1e-9*max(1,abs(t[0]));return int(z[y]==t[0]>t[1]),float(-np.log2(p[y])),float(((p-np.eye(len(p))[y])**2).sum()),float(p.max())
for f in [*D.glob('dev_test_*.npz'),*D.glob('dev_bent_*.npz')]:
    d=np.load(f);kind=f.stem.split('_')[2];test=('bent ' if '_bent_' in f.name else '')+kind;Z=scaled(kind,d);assert np.isfinite(Z).all()
    for i in range(len(Z)):
        b,j,m,w=str(d['block'][i]),int(d['site'][i]),str(d['method'][i]),str(d['views'][i]);m='plain' if 'plain' in f.stem else m;l={'clean':'as found','sparse':'sparse','single':'none'}[str(d['links'][i])];assert B[b]['split']=='test';u=one(Z[i],j,OLD[f'polar full {w}'] if (kind,m)==('stand','old') else O[f"{'turn' if kind=='stand' else kind} {m} {w}"]);r=R[test,b,str(j),l,w,N[m]];assert u[0]==int(r['hit']) and abs(u[1]-float(r['bits']))<1e-6 and abs(u[2]-float(r['brier']))<1e-6;G[test,l,w,m,int(b),j]=u;n+=1
s=np.load(D/'turn/baseline_test.npz');k=list(s['method']).index('soft_off')
for i in range(len(s['site'])):b,j=int(s['region'][i]),int(s['site'][i]);u=one(s['z'][i][k],j,O['turn soft six']);r=R['turn',str(b),str(j),'as found','six',N['soft']];assert u[0]==int(r['hit']) and abs(u[1]-float(r['bits']))<1e-6;G['turn','as found','six','soft',b,j]=u;n+=1
assert n==len(R);print('decisions recomputed',n,'ties',ties)
def pair(c,a,b):
    K=sorted(k[4:] for k in G if k[:4]==(*c,a));assert K==sorted(k[4:] for k in G if k[:4]==(*c,b));reg=np.array([k[0] for k in K]);A,Bb=(np.array([G[(*c,m,*k)][:2] for k in K]) for m in (a,b));h=A[:,0]-Bb[:,0];x=A[:,1]-Bb[:,1];W,L=int((h>0).sum()),int((h<0).sum());I=np.concatenate([rng.choice(np.flatnonzero(reg==r),(10000,(reg==r).sum())) for r in np.unique(reg)],1);ci=lambda u:np.percentile(u[I].mean(1),[2.5,97.5]);print(*c,a,'against',b,'%d and %d of %d, corrected %d broken %d, exact sign test p %.2g, %+.1f points (%+.1f to %+.1f), %+.3f bits (%+.3f to %+.3f)'%(A[:,0].sum(),Bb[:,0].sum(),len(K),W,L,binomtest(W,W+L).pvalue if W+L else 1,100*h.mean(),*100*ci(h),x.mean(),*ci(x)))
for c,a,b in ((('drive','none','all'),'new','old'),(('turn','sparse','six'),'new','old'),(('turn','as found','six'),'new','soft'),(('stand','sparse','six'),'new','old'),(('drive','none','all'),'new','plain'),(('turn','sparse','six'),'new','plain'),(('bent drive','none','all'),'new','old'),(('bent drive','none','all'),'new','rise')):pair(c,a,b)
for m in ('old','new'):x=[G[k] for k in G if k[:4]==('drive','none','all',m)];print('drives',N[m],'above 90%% confidence: %d right of %d'%(sum(u[0] for u in x if u[3]>.9),sum(u[3]>.9 for u in x)))
# 4 photographs from the Moon, recounted from the stored scores
S={(r['mission'],r['links'],r['views'],r.get('part',''),r['method']):r for r in rows(HERE/'real.csv')};d=np.load(D/'real_ch3.npz')
for m in ('none','rise','new'):
    k=(d['method']==m)&(d['n']==d['n'].max());t=lambda s:(lambda z:z[np.isfinite(z)])(d['score'][k&(d['places']==s)][0]);a=1+int((t(0)[1:]>=t(0)[0]).sum());w=1+sum(int((t(s)[1:]>=t(s)[0]).sum()) for s in range(1,11));r=S['Chandrayaan-3','none','all','',N[m]];assert (a,w)==(int(r['rank_of_11']),int(r['rank_of_201']));print('Chandrayaan-3',m,'rank %d of 11, %d of 201'%(a,w))
d=np.load(D/'surveyor_scores.npz');S=rows(HERE/'surveyor.csv')
for r in S:
    w,m=r['lander'][-1],'old' if r['method'].startswith('matcher') else 'new';q=[d[k] for k in d.files if k.startswith(f'{w}|{m}|') and not k.endswith('|0')];a=1+sum(int((z[1:]>=z[0]).sum()) for z in q);z=d[f'{w}|{m}|0'];assert (a,1+int((z[1:]>=z[0]).sum()))==(int(r['rank']),int(r['rank_of_11']));print(r['lander'],m,'rank %s of 11, %d of %d'%(r['rank_of_11'],a,1+sum(len(z)-1 for z in q)))
OC=json.loads((ROOT/'south_pole/config.json').read_text())['output'];AB={'old, no Sun':(ROOT/'south_pole/data/replay.npz','none','mare none'),'old, Sun':(ROOT/'south_pole/data/replay.npz','self','mare self'),'new, no Sun':(D/'real_apollo.npz','none','turn none'),'new, Sun':(D/'real_apollo.npz','new','turn new'),'without missing relief, Sun':(D/'plain_real_apollo.npz','new','turn plain')};GR=(('all',lambda s,m,p:p in ('region','mission','known')),('Apollo 11, 12 and 14',lambda s,m,p:p=='region'),('Apollo 15 and 17, eight newer',lambda s,m,p:p=='mission'),('Apollo 15 to 17, 52 known',lambda s,m,p:p=='known'));A_=[]
for w in ('all','six'):
    got={}
    for a,(f,m,c) in AB.items():
        e=np.load(f);k=np.flatnonzero((e['method']==m)&(e['views']==w));got[a]={(str(e['set'][i]),int(e['mission'][i]),str(e['part'][i]),int(e['panorama'][i])):one(e['score'][i][np.isfinite(e['score'][i])],int(e['station'][i]),(OC if a.startswith('old') else O)[f'{c} {w}']) for i in k}
        for g,q in GR:x=np.array([u[:2] for t,u in got[a].items() if q(*t[:3])]);A_.append(dict(photographs=g,views=w,method=a,n=len(x),correct=int(x[:,0].sum()),bits=round(float(x[:,1].mean()),3)))
    for a,b in (('new, Sun','old, Sun'),('new, Sun','without missing relief, Sun'),('without missing relief, Sun','old, Sun')):
        K=sorted(t for t in got[a] if GR[0][1](*t[:3]));assert set(got[a])==set(got[b]) and len(K)==89;h=np.array([got[a][t][0]-got[b][t][0] for t in K]);x=np.array([got[a][t][1]-got[b][t][1] for t in K]);I=rng.integers(89,size=(20000,89));print('Apollo',w,'views:',a,'against',b,'%+d, corrected %d broken %d, %+.1f points (%+.1f to %+.1f), %+.3f bits (%+.3f to %+.3f)'%(h.sum(),(h>0).sum(),(h<0).sum(),100*h.mean(),*100*np.percentile(h[I].mean(1),[2.5,97.5]),x.mean(),*np.percentile(x[I].mean(1),[2.5,97.5])))
for r in A_:print('   ',r['photographs'],'|',r['views'],'views |',r['method'],'%d of %d, %.2f bits'%(r['correct'],r['n'],r['bits']))
with open(HERE/'apollo.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(A_[0]));w.writeheader();w.writerows(A_)
c=np.load(D/'real_ce3.npz');e=np.load(D/'plain_real_ce3.npz');W=[]
for l in ('full','sparse'):
    for w in ('all','six'):
        for d_,m,t in ((c,'none','new, no Sun'),(c,'new','new, Sun'),(e,'new','without missing relief, Sun')):
            k=(d_['links']==l)&(d_['views']==w)&(d_['method']==m);z=[d_['score'][k&(d_['panorama']==i)&(d_['places']=='ten')][0][:11] for i in range(8)];q=[1+sum(int((s[1:21]>=s[0]).sum()) for s in d_['score'][k&(d_['panorama']==i)&(d_['places']!='ten')]) for i in range(8)];print("Chang'e 3",'all links' if l=='full' else 'sparse links',w,'views |',t,'first of eleven',sum(int(s[0]>s[1:].max()) for s in z),'ranks of 201',*q)
            if d_ is c:r=next(r for r in rows(HERE/'real.csv') if (r['mission'],r['links'],r['views'],r['method'])==("Chang'e 3",'as measured' if l=='full' else l,w,N[m]));assert r['ranks_of_201']==' '.join(map(str,q)) and int(r['correct'])==sum(int(s[0]>s[1:].max()) for s in z)
d=np.load(D/'plain_real_ch3.npz');t=lambda s:(lambda z:z[np.isfinite(z)])(d['score'][(d['n']==d['n'].max())&(d['places']==s)][0]);print('Chandrayaan-3 without missing relief rank %d of 11, %d of 201'%(1+int((t(0)[1:]>=t(0)[0]).sum()),1+sum(int((t(s)[1:]>=t(s)[0]).sum()) for s in range(1,11))))
# 5 controls
for c,what in (('swap','another map, no right candidate: how often the place with the same number wins'),('flip','candidates in reverse order')):
    f=D/f'dev_control_{c}_drive.npz'
    if f.exists():
        d=np.load(f)
        for m in ('old','new'):
            k=d['method']==m;print(what,m,'%d of %d'%(d['hit'][k].sum(),k.sum()))
            if c=='flip':q=np.concatenate([(lambda e:e['score'][(e['method']==m)&np.isin(e['block'],d['block'])])(np.load(D/f'dev_test_drive_low{i}.npz')) for i in (1,2)]);print('   largest difference from the test scores %.3g'%abs(q-d['score'][k]).max(),'same choices %d of %d'%((q.argmax(1)==d['score'][k].argmax(1)).sum(),k.sum()))
