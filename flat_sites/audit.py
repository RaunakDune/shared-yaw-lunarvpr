"""Independent checks after the test. NumPy and SciPy, no code shared with report.py.  python audit.py"""
import csv,json,hashlib
import numpy as np
from pathlib import Path
from scipy.special import softmax
from scipy.stats import binomtest
from scipy.optimize import minimize_scalar
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;D=HERE/'data';rows=lambda p:list(csv.DictReader(open(p)));C=json.loads((HERE/'config.json').read_text())
F=[l.split('  ') for l in (HERE/'freeze.sha256').read_text().splitlines()];assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for h,p in F);print('frozen files unchanged',len(F))
# 1 geography
R=json.loads((HERE/'regions.json').read_text());sp={s:[k for k in R if R[k]['split']==s] for s in ('train','calibration','test')};v=lambda k:(lambda a,b:np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]))(*np.deg2rad(R[k]['center'][1:]))
print({s:len(k) for s,k in sp.items()},'nearest test region to a development region %.0f km'%min(1737.4*np.arccos(np.clip(v(a)@v(b),-1,1)) for a in sp['test'] for b in sp['train']+sp['calibration']))
# 2 choice of settings and output scale
S=list(csv.reader(open(HERE/'scan.csv')))[1:];b=min(S,key=lambda r:float(r[3])+float(r[6]));print('lowest sum of log losses in the scan:',b[0],'settings used',{k:C['settings'][k] for k in ('s0','s1','tau','cut')})
c=np.load(D/'dev_calibration.npz');assert set(map(str,c['region']))==set(sp['calibration'])
for m in ('center','far','search'):
    for w in ('all','six'):
        k=(c['method']==m)&(c['views']==w)&(c['arm']=='gear');z,y=c['score'][k],c['site'][k];g=lambda t:-np.log2(softmax(np.exp(t)*z,1)[np.arange(len(y)),y]).mean();r=minimize_scalar(g,bounds=(-4,1.5),method='bounded');b,e=C['output'][f'{m} {w}'];print('output multiplier',m,w,'refit %.3f used %.3f loss %.3f and %.3f'%(np.exp(r.x),b,r.fun,g(np.log(b))));assert e==0
# 3 every simulated decision
d=np.load(D/'dev_test.npz');q=np.load(D/'baseline_test.npz');P=rows(HERE/'predictions.csv');N={'center':'listed position only','far':'no near ground, position search','search':'position search','soft_off':'soft solver','filter_off':'trajectory filter','soft_sky':'soft skyline score'};G={}
assert set(map(str,d['region']))==set(sp['test'])==set(map(str,q['region'])) and json.loads(str(d['q']))==C['settings'] and np.isfinite(d['score']).all()
def add(key,z,y,b,e):
    p=softmax(np.asarray(z,float)*b)*(1-e)+e/len(z);s=np.sort(z)[::-1];G[key]=(int(z[y]==s[0] and s[0]-s[1]>1e-9*max(1,abs(s[0]))),float(-np.log2(p[y])),float(((p-np.eye(len(z))[y])**2).sum()),float(p.max()),bool(s[0]-s[1]<=1e-9*max(1,abs(s[0]))))
for i in range(len(d['site'])):m,w=str(d['method'][i]),str(d['views'][i]);add((int(d['region'][i]),int(d['site'][i]),str(d['arm'][i]),w,N[m]),d['score'][i],int(d['site'][i]),*C['output'][f'{m} {w}'])
for i in range(len(q['site'])):
    for n in ('soft_off','filter_off','soft_sky'):add((int(q['region'][i]),int(q['site'][i]),str(q['arm'][i]),'six',N[n]),q['z'][i,list(q['method']).index(n)],int(q['site'][i]),*q['setting'][list(q['setting_name']).index(n)])
assert len(P)==len(G)
for r in P:g=G[int(r['region']),int(r['site']),r['arm'],r['views'],r['method']];assert g[0]==int(r['hit']) and abs(g[1]-float(r['bits']))<1e-6 and abs(g[2]-float(r['brier']))<1e-6
print('simulated decisions recomputed',len(G),'ties',sum(g[4] for g in G.values()));K=sorted({k[:2] for k in G});print('panoramas per arm',len(K),'every method on every panorama',all((*k,a,w,m) in G for k in K for a in ('gear','obs') for w,ms in (('all',list(N.values())[:3]),('six',N.values())) for m in ms))
# 4 paired comparisons with other random numbers
rng=np.random.default_rng(5);reg=np.array([k[0] for k in K])
def pair(arm,a,b):
    A,B=(np.array([G[(*k,arm,*t)][:2] for k in K]) for t in (a,b));h=A[:,0]-B[:,0];x=A[:,1]-B[:,1];W,L=int((h>0).sum()),int((h<0).sum());I=np.concatenate([rng.choice(np.flatnonzero(reg==r),(10000,(reg==r).sum())) for r in np.unique(reg)],1);ci=lambda u:np.percentile(u[I].mean(1),[2.5,97.5])
    print(arm,'%s, %s against %s, %s: %d and %d of %d, corrected %d broken %d, exact sign test p %.2g, %+.1f points (%+.1f to %+.1f), %+.3f bits (%+.3f to %+.3f)'%(a[1],a[0],b[1],b[0],A[:,0].sum(),B[:,0].sum(),len(K),W,L,binomtest(W,W+L).pvalue if W+L else 1,100*h.mean(),*100*ci(h),x.mean(),*ci(x)))
S_,L_,F_,O_='position search','listed position only','no near ground, position search','soft solver'
for arm,a,b in (('gear',('all',S_),('all',F_)),('gear',('all',S_),('all',L_)),('gear',('six',S_),('six',O_)),('gear',('six',S_),('six',L_)),('gear',('six',L_),('six',O_)),('obs',('all',S_),('all',F_)),('obs',('all',S_),('all',L_)),('obs',('six',S_),('six',O_))):pair(arm,a,b)
for arm in ('gear','obs'):
    for w in ('all','six'):
        k=(d['arm']==arm)&(d['views']==w)&(d['method']=='search');e,h=d['error'][k],d['hit'][k]>0;print(arm,w,'position error of the search at the true site: median %.0f m, within 20 m %.0f%%, median where the site was missed %s'%(np.median(e),100*(e<=20).mean(),'%.0f m'%np.median(e[~h]) if (~h).any() else 'none'))
# 5 Apollo
U={(r['set'],r['part'],r['mission'],r['panorama'],r['views'],r['method']):r for r in rows(HERE/'apollo.csv')};T={};bad=0
for s in ('new','known'):
    a=np.load(D/f'apollo_{s}.npz')
    for i in range(len(a['station'])):
        m,w=str(a['method'][i]),str(a['views'][i]);z=a['score'][i];z=z[np.isfinite(z)];y=int(a['station'][i]);p=softmax(z*C['output'][f'{m} {w}'][0]);t=np.sort(z)[::-1];h=int(z[y]==t[0]>t[1]);r=U[s,str(a['part'][i]),str(a['mission'][i]),str(a['panorama'][i]),w,N[m]];bad+=h!=int(r['hit']) or abs(-np.log2(p[y])-float(r['bits']))>1e-6
        if str(a['part'][i])!='traverse':f='known' if s=='known' else 'Apollo 11 and 12' if a['mission'][i]<13 else 'other new';T.setdefault((f,w,m),[]).append((int(a['mission'][i]),int(a['panorama'][i]),h,p.max(),int((z>z[y]).sum())+1,len(z)))
print('Apollo decisions recomputed',len(U),'that differ',bad)
for f in ('Apollo 11 and 12','other new','known'):
    for w in ('all','six'):print(f,w,{m:'%d of %d'%(sum(t[2] for t in T[f,w,m]),len(T[f,w,m])) for m in ('center','far','search')})
for f in ('Apollo 11 and 12','other new','known'):
    A,B=(sorted(T[f,'all',m]) for m in ('search','center'));print(f,'all views, search against listed position: corrected',sum(a[2]>b[2] for a,b in zip(A,B)),'broken',sum(a[2]<b[2] for a,b in zip(A,B)),'above 90%% confidence %d right of %d'%(sum(t[2] for t in A if t[3]>.9),sum(t[3]>.9 for t in A)))
x=T['Apollo 11 and 12','all','search'];print('Apollo 11 and 12, rank of the true site among %d'%x[0][5],[t[4] for t in sorted(x)],'chance of at least this many right by guessing %.2f'%binomtest(sum(t[2] for t in x),len(x),1/x[0][5],alternative='greater').pvalue)
# 6 later analyses
q=rows(HERE/'place.csv');a=[r for r in q if r['distance']];b=[r for r in q if r['bearing_error']];print('Apollo 11: distance from the published camera station %s m, rank with the camera there %s, mean %.1f'%([round(float(r['distance'])) for r in a],[int(r['rank_at_true_place']) for r in a],np.mean([int(r['rank_at_true_place']) for r in a])))
z=np.load(D/'apollo_new.npz');k=np.flatnonzero((z['mission']==11)&(z['views']=='all')&(z['method']=='center'));print('Apollo 11: mean rank at the listed coordinate %.1f'%np.mean([(z['score'][i][np.isfinite(z['score'][i])]>z['score'][i][z['station'][i]]).sum()+1 for i in k]))
print('Apollo 12: bearing error and rank',[(int(r['bearing_error']),int(r['rank'])) for r in b],'chance of at least four of six within 45 degrees %.3f'%binomtest(4,6,.25,alternative='greater').pvalue)
k=np.flatnonzero((z['mission']<13)&(z['views']=='all')&(z['method']=='search'));print('Apollo 11 and 12: linked groups of views',z['groups'][k].tolist())
u=rows(HERE/'unlinked.csv');print('calibration panoramas with fewer links:',{(l,m):sum(int(r['hit']) for r in u if (r['links'],r['method'])==(l,m)) for l in ('full','broken','single') for m in ('center','search')},'of',len(u)//6)
