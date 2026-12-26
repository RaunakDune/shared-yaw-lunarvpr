"""Independent checks after the test. NumPy and SciPy.  python audit.py [INPUTS]     INPUTS as for rescore.py, only for the check against new image inputs"""
import csv,sys,json,hashlib,itertools
import numpy as np
from pathlib import Path
from scipy.special import logsumexp
from scipy.stats import binomtest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;D=HERE/'data';rows=lambda p:list(csv.DictReader(open(p)))
line=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()
F=(HERE/'freeze.sha256').read_text().splitlines();assert all(line(ROOT/l.split('  ')[1])==l for l in F);print('frozen files unchanged',len(F))
# 1 focal length from the film geometry alone
f=np.load(HERE/'focal.npz');P=rows(HERE/'focal.csv')
for m,s in zip(f['scale_missions'],f['scale']):
    a=f[f'scan{m}'];r=f[f'rectified{m}'];side=61.1*s*512/a[~r];print('Apollo %d: %.3f px per mm, crop %.0f to %.0f of 1,100 px, field of view of the middle half %.2f to %.2f deg'%(m,s,side.min(),side.max(),*np.rad2deg(2*np.arctan(256/np.percentile(a,[75,25])))))
# 2 archived logits against the control
L=np.load(D/'logits_old.npz');N=np.load(D/'logits_new.npz');M={'sky':'attitude, skyline only','independent':'attitude, no rotations','full':'attitude model','pivot':'independent pivot','graph':'pose graph','bundle':'robust bundle'}
A=np.load(ROOT/'marginal/apollo.npz');C=np.load(ROOT/'continuous/apollo.npz')
print('largest control difference in log score, masked %.1e'%max(np.abs(L[f'panoramas_masked|{n}|{m}']-A[f'{m}_{k}']).max() for m in (15,16,17) for k,n in M.items()),{f'unmasked {k} {m}':'%.1e'%np.abs(L[f'panoramas_unmasked|{n}|{m}']-C[f'{m}_{k if k!="bundle" else "full"}']).max() for m in (15,16,17) for k,n in list(M.items())[3:]})
# 3 every decision, log loss and Brier score of the rerun recomputed from the logits
bad=0;n=0
for tag,Z in (('old',L),('new',N)):
    R={}
    for r in rows(D/f'decisions_{tag}.csv'):R.setdefault((r['study'],r['method'],r['mission']),[]).append(r)
    for k in Z.files:
        s,a,m=k.split('|');q=R[s,a,m];z=Z[k].astype(float);y=np.array([int(r['station']) for r in q]);lp=z-logsumexp(z,1,keepdims=True);b=-lp[np.arange(len(y)),y]/np.log(2);t=np.eye(z.shape[1])[y];br=((np.exp(lp)-t)**2).sum(1);n+=len(q)
        rank=(z>=z[np.arange(len(y)),y][:,None]).sum(1);h=np.array([int(r['hit']) for r in q])
        if s!='photographs':assert np.abs(b-[float(r['bits']) for r in q]).max()<2e-3 and np.abs(br-[float(r['brier']) for r in q]).max()<2e-3
        bad+=int((h!=(rank==1)).sum()) if s!='photographs' else int((h>(rank==1)).sum())
print('decisions recomputed',n,'that differ',bad)
# 4 single photographs from the raw scores
for tag in ('old','magazine','scan'):
    d=np.load(D/f'photos_{tag}.npz');o={}
    for a in ('processed','best'):
        o[a]=[]
        for m in (15,16,17):z=d[f'{a}{m}'];y=d[f'truth{m}'];g=np.sort(z,1);o[a].append(int(((z[np.arange(len(y)),y]==g[:,-1])&(g[:,-1]>g[:,-2])&(d[f'vis_{a}{m}']>=.1)).sum()))
    print('photographs',tag,o,{a:sum(v) for a,v in o.items()})
d,e=(np.load(D/f'photos_{t}.npz') for t in ('old','scan'));W=X=0
for m in (15,16,17):
    h=[];y=d[f'truth{m}']
    for q in (d,e):z=q[f'best{m}'];h.append((z.argmax(1)==y)&(q[f'vis_best{m}']>=.1)&((z==z.max(1,keepdims=True)).sum(1)==1))
    W+=int((h[1]&~h[0]).sum());X+=int((h[0]&~h[1]).sum())
print('photographs corrected and broken',W,X)
# 5 the unscored film from its station scores
sys.path.insert(0,str(ROOT/'camera_offset'));cfg=json.loads((ROOT/'camera_offset/config.json').read_text());from report import setting
S=np.load(D/'scores_new.npz');U={(r['part'],r['panorama'],r['method']):r for r in rows(HERE/'unscored.csv')};pano=json.loads((HERE/'panoramas.json').read_text());G={}
for i,j in itertools.product(range(len(S['z'])),range(len(S['method']))):
    a,eps=setting(str(S['method'][j]));z=S['z'][i,j];z=z[np.isfinite(z)]*a;y=int(S['station'][i]);p=(1-eps)*np.exp(z-logsumexp(z))+eps/len(z);u=U[str(S['part'][i]),str(S['panorama'][i]),str(S['method'][j])];h=np.flatnonzero(z>=z.max()-1e-9*max(1,abs(z.max()))).tolist()==[y]
    assert h==bool(int(u['hit'])) and abs(-np.log2(p[y])-float(u['bits']))<1e-5;G[str(S['method'][j]),str(S['part'][i]),int(S['panorama'][i])]=(h,-np.log2(p[y]),p.max())
print('unscored film, posteriors recomputed',len(G))
main=[(p,i) for p,i in {(a[1],a[2]) for a in G} if p!='traverse'];assert len(main)==29
for a,b in (('filter_off','soft_off'),('filter_off','filter_rot')):
    x=np.array([[G[a,*k][0],G[b,*k][0],G[a,*k][1]-G[b,*k][1]] for k in main]);w,l=int((x[:,0]>x[:,1]).sum()),int((x[:,0]<x[:,1]).sum());st=[(pano[i]['mission'],pano[i]['station']) for _,i in main];rng=np.random.default_rng(3);B=[]
    for _ in range(4000):
        ix=[]
        for m in sorted({s[0] for s in st}):
            q=sorted({s for s in st if s[0]==m})
            for c in rng.integers(len(q),size=len(q)):ix+=[k for k,s in enumerate(st) if s==q[c]]
        B.append(x[ix].mean(0))
    B=np.array(B);print(a,'against',b,int(x[:,0].sum()),int(x[:,1].sum()),'corrected',w,'broken',l,'exact sign test p %.3f'%binomtest(w,w+l).pvalue,'accuracy interval %.1f to %.1f points'%tuple(100*np.percentile(B[:,0]-B[:,1],[2.5,97.5])),'bits %+.3f (%+.3f to %+.3f)'%(x[:,2].mean(),*np.percentile(B[:,2],[2.5,97.5])))
for a in ('filter_off','soft_off','soft_sky','filter_rot'):
    x=[G[a,*k] for k in main];print(a,'above 90%% confidence: %d right of %d'%(sum(h for h,_,c in x if c>.9),sum(c>.9 for *_,c in x)))
# 6 candidates
K=np.load(HERE/'maps.npz');T=1737400*np.pi/180
for m in (11,12,14):
    q=K[f'site{m}'];g=np.hypot(q[:,None,0]-q[None,:,0],(q[:,None,1]-q[None,:,1])*np.cos(np.deg2rad(q[0,0])))*T;dec=np.array([str(s).startswith('decoy') for s in K[f'name{m}']]);v=g[dec]+np.eye(len(q))[dec]*1e9;print('Apollo',m,'decoys',int(dec.sum()),'nearest neighbor %.0f m'%v.min(),'farthest from the lunar module %.0f m'%g[0][dec].max(),'horizon relief, SD in deg, stations',np.round(K[f'bank{m}'][~dec].std(1),2).tolist(),'decoys %.2f to %.2f'%(K[f'bank{m}'][dec].std(1).min(),K[f'bank{m}'][dec].std(1).max()))
