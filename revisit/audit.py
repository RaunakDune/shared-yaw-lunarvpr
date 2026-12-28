"""Checks with a second program in plain numpy that shares no code with heading.py, fuse.py and report.py.   python audit.py      needs the data of test.sh, and HG and NEWFILM"""
import json,csv,os,sys,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;HG=Path(os.environ['HG']);B=json.loads((H/'blocks.json').read_text());O=json.loads((HG/'blocks.json').read_text());C=json.loads((H/'config.json').read_text());bad=0
def check(name,ok):
    global bad;bad+=not ok;print('ok  ' if ok else 'FAIL',name,flush=True)
for l in (H/'networks.sha256').read_text().splitlines():h,f=l.split();check(f'{f} is the frozen file',hashlib.sha256((H/f).read_bytes()).hexdigest()==h)
def km(a,b):r=np.deg2rad;x=np.sin(r(a[1]))*np.sin(r(b[1]))+np.cos(r(a[1]))*np.cos(r(b[1]))*np.cos(r(a[2]-b[2]));return 1737.4*np.arccos(np.clip(x,-1,1))
T=[b for b in B if B[b]['split']=='test'];d=min(km(B[a]['center'],v['center']) for a in T if 'center' in B[a] for v in list(O.values())+[B[x] for x in B if B[x]['split']!='test'] if 'center' in v);check('test mare is at least 100 km from all earlier blocks (%.0f km)'%d,d>=100)
use={B[b]['region'] for b in B if B[b]['split']=='develop' and 'region' in B[b]};check('no training or development in the polar test regions',not use&{B[b]['region'] for b in T if 'region' in B[b]})
S=lambda b,D:np.array(json.loads((D/f'terr/block{b}.json').read_text())['stations']);near=min(np.hypot(*(p-q)) for a in T if 'region' in B[a] for b in O if O[b].get('region')==B[a]['region'] for p in S(a,H) for q in S(b,HG));print('     nearest station of the last study at the pole %.0f m'%near)
Z=[np.load(H/f'data/both_test_{x}.npz') for x in 'ab'];a={k:np.concatenate([z[k] for z in Z]) for k in Z[0].files};open_=lambda f:(lambda z:{k:z[k] for k in z.files})(np.load(H/f'data/{f}.npz'));F,P=open_('facts_test'),open_('pairs_testft');fi={(int(b),int(s)):i for i,(b,s) in enumerate(zip(F['block'],F['site']))};pi={(int(b),int(s)):i for i,(b,s) in enumerate(zip(P['block'],P['site']))};lse=lambda x,ax:(lambda m:np.squeeze(m,ax)+np.log(np.exp(x-m).sum(ax)))(x.max(ax,keepdims=True));A_,b_,c_=C['view'];R={(r['views'],r['old_photographs'],r['method']):r for r in csv.DictReader(open(H/'test.csv')) if r['group']=='all'}
for V,nv in (('six',6),('three',3)):
    k=(a['views']==V)&(a['have']=='all');case={}
    for m,b,s,x in zip(a['method'][k],a['block'][k],a['site'][k],a['score'][k]):case.setdefault((int(b),int(s)),{})[str(m)]=x
    hit={};bits={}
    for (b,s),x in case.items():
        i,p=fi[b,s],pi[b,s];n=int(F['photographs'][i]);v=np.arange(n) if n<=nv else np.unique(np.rint(np.arange(nv)*n/nv).astype(int));L=np.zeros(11);free=np.zeros(11)
        for q in range(11):
            y=P['yaw'][p][q];r=np.isfinite(y);K=P['cosine'][p][q][v][:,r];free[q]=K.max(1).mean();t=0
            for g in set(F['group'][i][v].astype(int)):
                u=[e for e in range(len(v)) if int(F['group'][i][v[e]])==g];prior=lse(F['sun'][i][v[u]].sum(0)+F['bends'][:,None],0);z=np.zeros(180)
                for e in u:off=np.abs((y[r][None]-F['yaw'][i][v[e]]-np.arange(0,360,2)[:,None]+180)%360-180);z+=(K[e][None]-c_*np.maximum(off-15,0)/30).max(1)-b_
                t+=lse(A_/len(v)*z+prior,0)-lse(prior,0)
            L[q]=t
        half=np.random.default_rng(872000+100*b+s).random(11)<.5
        for w,M in (('all',np.ones(11,bool)),('half',half),('gone',np.arange(11)!=s)):
            c=C['output'];sc=dict(terrain=c[f'terrain {V}']['T']*x['terrain'],descriptor=np.where(M,c[f'descriptor {V}']['D']*(free-c[f'descriptor {V}']['zero']),0),images=np.where(M,c[f'images {V}']['I']*L,0),joint=c[f'joint {V}']['B']*np.where(M,x['both'],x['terrain']));sc['separate']=c[f'separate {V}']['T']*x['terrain']+c[f'separate {V}']['I']*np.where(M,L,0)
            for m,z in sc.items():hit.setdefault((V,w,m),[]).append(z.argmax()==s and (z==z.max()).sum()==1);bits.setdefault((V,w,m),[]).append((lse(z,0)-z[s])/np.log(2))
    q=[(k,sum(h),int(R[k]['correct']),np.mean(bits[k]),float(R[k]['bits'])) for k,h in hit.items() if k in R];check(f'{V} photographs: {len(q)} counts agree with test.csv',all(x[1]==x[2] for x in q));check('   log loss agrees, largest difference %.4f'%max(abs(x[3]-x[4]) for x in q),max(abs(x[3]-x[4]) for x in q)<.003)
keep=json.loads((Path(os.environ['NEWFILM'])/'data/keep.json').read_text());f=list(csv.DictReader(open(H/'film.csv')));check('film: every set has its photographs from keep.json',all(int(r['photographs'])<=len(keep[r['set']]) for r in f));old=set()
D=[np.load(H/f'data/film_both{i}.npz') for i in range(2)];lab={}
for z in D:
    for k in z.files:
        if k.endswith('_ratio_all'):n=k.split('_')[0];s=z[k].astype(float).sum(0);lab[n]=int(s.argmax()==int(z[f'{n}_true']))
check('film: images with all photographs %d'%sum(lab.values()),all(lab[r['set']]==int(r['all_images']) for r in f))
print('all checks passed' if not bad else f'{bad} checks failed');sys.exit(bool(bad))
