"""Independent checks after the test. NumPy and SciPy, no code shared with report.py.  python audit.py"""
import csv,json,hashlib
import numpy as np
from pathlib import Path
from scipy.special import softmax
from scipy.stats import binomtest,binom
from scipy.optimize import minimize_scalar
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;D=HERE/'data';rows=lambda p:list(csv.DictReader(open(p)));C=json.loads((HERE/'config.json').read_text());O=C['output']
F=[l.split('  ') for l in (HERE/'freeze.sha256').read_text().splitlines()];assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for h,p in F);print('frozen files unchanged',len(F))
# 1 geography
R={**{k:v for k,v in json.loads((HERE/'regions.json').read_text()).items()}};old=json.loads((ROOT/'flat_sites/regions.json').read_text());v=lambda c:(lambda a,b:np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]))(*np.deg2rad(c[1:]));dev=[r['center'] for r in R.values() if r['split']!='test']+[r['center'] for r in old.values()];test=[r['center'] for r in R.values() if r['split']=='test'];print({s:sum(r['split']==s for r in R.values()) for s in dict.fromkeys(r['split'] for r in R.values())},'nearest test region to any earlier region %.0f km'%min(1737.4*np.arccos(np.clip(v(a)@v(b),-1,1)) for a in test for b in dev))
# 2 output scale from the calibration scores
c=np.load(D/'dev_calibration.npz');assert set(map(str,c['region']))=={k for k in R if R[k]['split']=='calibration'}
for key,b in O.items():
    m,w=key.rsplit(' ',1);k=(c['method']==m)&(c['views']==w)&(c['links']=='sparse');z,y=c['score'][k],c['site'][k];g=lambda t:-np.log2(softmax(np.exp(t)*z,1)[np.arange(len(y)),y]).mean();r=minimize_scalar(g,bounds=(-4,1.4),method='bounded');assert g(np.log(b))<r.fun+.002,key
print('output multipliers within 0.002 bits of the optimum',len(O))
# 3 every simulated decision
N=dict(none='position search, no Sun',sun='position search, Sun',listed='listed position, no Sun',listed_sun='listed position, Sun',join='position search, Sun joins groups only',reversed='position search, Sun turned by 180 degrees',exact='position search, true headings');M=lambda m,w:O[('sun' if m in ('reversed','exact') else m)+' '+w]
d=np.load(D/'dev_test.npz');assert set(map(str,d['region']))=={k for k in R if R[k]['split']=='test'} and np.isfinite(d['score']).all() and {k:json.loads(str(d['s']))[k] for k in C['sun']}==C['sun'] and json.loads(str(d['q']))==json.loads((ROOT/'flat_sites/config.json').read_text())['settings'];G={};ties=0
P={(r['region'],r['site'],r['links'],r['views'],r['method']):r for r in rows(HERE/'predictions.csv')};assert len(P)==len(d['site'])
for i in range(len(d['site'])):
    m,w,l=str(d['method'][i]),str(d['views'][i]),str(d['links'][i]);z=d['score'][i];y=int(d['site'][i]);p=softmax(z*M(m,w));t=np.sort(z)[::-1];ties+=t[0]-t[1]<=1e-9*max(1,abs(t[0]));h=int(z[y]==t[0]>t[1]);r=P[str(d['region'][i]),str(y),l,w,N[m]];assert h==int(r['hit']) and abs(-np.log2(p[y])-float(r['bits']))<1e-6 and abs(((p-np.eye(11)[y])**2).sum()-float(r['brier']))<1e-6;G[int(d['region'][i]),y,l,w,m]=(h,float(-np.log2(p[y])),float(p.max()))
K=sorted({k[:2] for k in G});print('simulated decisions recomputed',len(G),'ties',ties,'panoramas',len(K),'every method on every panorama',all((*k,'sparse','all',m) in G for k in K for m in N))
rng=np.random.default_rng(9);reg=np.array([k[0] for k in K]);I=np.concatenate([rng.choice(np.flatnonzero(reg==r),(10000,(reg==r).sum())) for r in np.unique(reg)],1)
def pair(l,w,a,b):
    A,B=(np.array([G[(*k,l,w,m)][:2] for k in K]) for m in (a,b));h=A[:,0]-B[:,0];x=A[:,1]-B[:,1];W,L=int((h>0).sum()),int((h<0).sum());ci=lambda u:np.percentile(u[I].mean(1),[2.5,97.5]);print(f'{l} links, {w} views, {a} against {b}: %d and %d of %d, corrected %d broken %d, exact sign test p %.2g, %+.1f points (%+.1f to %+.1f), %+.3f bits (%+.3f to %+.3f)'%(A[:,0].sum(),B[:,0].sum(),len(K),W,L,binomtest(W,W+L).pvalue if W+L else 1,100*h.mean(),*100*ci(h),x.mean(),*ci(x)))
for a in (('sparse','all','sun','none'),('sparse','all','sun','listed_sun'),('sparse','all','join','none'),('sparse','all','sun','reversed'),('sparse','six','sun','none'),('full','all','sun','none')):pair(*a)
for m in ('none','sun'):x=[G[(*k,'sparse','all',m)] for k in K];print(m,'above 90%% confidence: %d right of %d'%(sum(h for h,_,q in x if q>.9),sum(q>.9 for *_,q in x)))
for m in ('none','sun'):k=(d['links']=='sparse')&(d['views']=='all')&(d['method']==m);print(m,'median position error %.0f m'%np.median(d['error'][k]))
g=d['groups'][(d['links']=='sparse')&(d['views']=='all')&(d['method']=='sun')];print('groups of views per panorama, 1, 2, ...:',np.bincount(g)[1:].tolist())
# 4 Apollo
T={};n=bad=0;U={(r['set'],r['part'],r['mission'],r['panorama'],r['views'],r['method']):r for r in rows(HERE/'apollo.csv')}
for s in ('eva2','new','known'):
    a=np.load(D/f'apollo_{s}.npz')
    for i in range(len(a['station'])):
        m,w,q=str(a['method'][i]),str(a['views'][i]),str(a['part'][i]);z=a['score'][i];z=z[np.isfinite(z)];y=int(a['station'][i]);p=softmax(z*M(m,w));t=np.sort(z)[::-1];h=int(z[y]==t[0]>t[1]);r=U[s,q,str(a['mission'][i]),str(a['panorama'][i]),w,N[m]];n+=1;bad+=h!=int(r['hit']) or abs(-np.log2(p[y])-float(r['bits']))>1e-6
        f='traverse, '+('decoys' if q=='region' else 'own stations') if s=='eva2' else 'known' if s=='known' else None if q=='traverse' else 'Apollo 11 and 12' if a['mission'][i]<13 else 'other new'
        if f:T.setdefault((f,w,m),[]).append((h,int((z>z[y]).sum())+1,len(z),float(p.max())))
print('Apollo decisions recomputed',n,'that differ',bad)
for f in ('traverse, decoys','traverse, own stations','Apollo 11 and 12','other new','known'):
    for w in ('all','six'):print(f,w,{m:'%d of %d'%(sum(t[0] for t in T[f,w,m]),len(T[f,w,m])) for m in ('none','sun','listed','listed_sun','join','reversed') if (f,w,m) in T})
x=T['traverse, decoys','all','none'];k=sum(t[0] for t in x);print('unscored traverse panoramas without the Sun: ranks',[t[1] for t in x],'chance of at least %d of %d by guessing among 11: %.1g'%(k,len(x),binom.sf(k-1,len(x),1/11)))
A={m:[t for f in ('traverse, decoys','Apollo 11 and 12','other new','known') for t in T[f,'all',m]] for m in ('none','sun')};L={}
for s in ('eva2','new','known'):
    a=np.load(D/f'apollo_{s}.npz')
    for i in range(len(a['station'])):
        m=str(a['method'][i])
        if m in A and a['views'][i]=='all' and str(a['part'][i]) not in ('own','traverse'):z=a['score'][i];p=softmax(z[np.isfinite(z)]*M(m,'all'));L.setdefault(m,[]).append(-np.log2(p[int(a['station'][i])]))
print('all film, all views:',{m:'%d of %d, %.2f bits'%(sum(t[0] for t in A[m]),len(A[m]),np.mean(L[m])) for m in A})
for m in A:print(m,'above 90%% confidence on film: %d right of %d'%(sum(t[0] for t in A[m] if t[3]>.9),sum(t[3]>.9 for t in A[m])),'on flat film %d right of %d'%tuple(f([t for g in ('traverse, decoys','Apollo 11 and 12') for t in T[g,'all',m] if t[3]>.9]) for f in (lambda q:sum(t[0] for t in q),len)))
q=rows(HERE/'positions.csv')
for s in dict.fromkeys(r['source'] for r in q):x=[(float(r['distance']),int(r['rank'])) for r in q if r['source']==s];print('position found at the true station against',s+':',x)
