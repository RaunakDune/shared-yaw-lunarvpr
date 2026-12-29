"""Checks with a second program in plain numpy that shares no code with galatea2.py and report.py.   python audit.py      needs the data of test.sh, REVISIT, HG and NEWFILM"""
import csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;RV=Path(os.environ['REVISIT']);HG=Path(os.environ['HG']);B=json.loads((H/'blocks.json').read_text());C=json.loads((H/'galatea2.json').read_text());O=json.loads((RV/'config.json').read_text());bad=0
def check(name,ok):
    global bad;bad+=not ok;print('ok  ' if ok else 'FAIL',name,flush=True)
for l in (H/'networks.sha256').read_text().splitlines():h,f=l.split();check(f'{f} is the frozen file',hashlib.sha256((H/f).read_bytes()).hexdigest()==h)
def km(a,b):r=np.deg2rad;x=np.sin(r(a[1]))*np.sin(r(b[1]))+np.cos(r(a[1]))*np.cos(r(b[1]))*np.cos(r(a[2]-b[2]));return 1737.4*np.arccos(np.clip(x,-1,1))
new=[b for b in B if b in ('921','922','923','924','925','926','931','932','933','934','935','936')];G={**{('h',k):v for k,v in json.loads((HG/'blocks.json').read_text()).items()},**{('r',k):v for k,v in B.items() if k not in new}};d=min(km(B[a]['center'],v['center']) for a in new if 'center' in B[a] for v in G.values() if 'center' in v);check('the new flat places are at least 100 km from every earlier one (%.0f km)'%d,d>=100)
use={v['region'] for v in G.values() if v.get('split') in ('develop','calibrate') and 'region' in v};check('no training, development or calibration in the polar test regions',not use&{B[b]['region'] for b in new if 'region' in B[b]})
lse=lambda x,ax=None:(lambda m:(np.squeeze(m,ax) if ax is not None else m)+np.log(np.exp(x-m).sum(ax)))(x.max(ax,keepdims=True) if ax is not None else x.max())
def terrain(T,bends,zs):
    """T (parts, k, z, bend, place)"""
    w=-.5*zs**2;w=w-lse(w);s=0
    for t in T.astype(float):s=s+lse(t+w[None,:,None,None],1)
    return np.array([lse(s[:,:,p]+bends[None]-np.log(len(s))) for p in range(s.shape[2])])
def photos(cos,old,yaw,group,sun,bends,w,own,P,a,b,c):
    """Log ratio of every place. cos (albums, photographs, old)"""
    h=np.arange(0,360,2);X=np.full((len(cos),len(yaw),180),0.)
    for r in range(len(cos)):
        ok=np.isfinite(old[r])&np.isfinite(cos[r]).all(0)
        for i in range(len(yaw)):off=np.abs((old[r][ok][None]-yaw[i]-h[:,None]+180)%360-180);X[r,i]=a*w[i]*((cos[r,i][ok][None]-c*np.maximum(off-15,0)/30).max(1)-b)
    Y=np.zeros((P,len(yaw),180))
    for p in range(P):
        r=np.flatnonzero(own==p)
        if len(r):Y[p]=lse(X[r],0)-np.log(len(r))
    s=np.zeros(P)
    for g in sorted(set(group)):
        q=[i for i in range(len(yaw)) if group[i]==g];u=lse(sun[q].sum(0)+bends[:,None],0);s+=np.array([lse(Y[p,q].sum(0)+u)-lse(u) for p in range(P)])
    return s
def cap(x,e):return np.logaddexp(x+np.log(1-e),np.log(e)) if e else x
win=lambda s,t:float(s[t]>np.delete(s,t).max())
bits=lambda s,t:(lse(s)-s[t])/np.log(2)
STEP=int(os.environ.get('STEP','1'))
for name in ('test','film'):
    rows={(r['kind'],r['photographs'],r['old_photographs'],r['block'],int(r['place'])):r for r in csv.DictReader(open(H/f'data/{name}_cases.csv'))}
    for kind in ('documents','panorama'):
        t=np.load(H/f'data/terrain_{name}_{kind}.npz');zn=np.load(H/f"data/images_{C['network']}_{name}_{kind}.npz") if '+' not in C['network'] else None;zs=[np.load(H/f'data/images_{n}_{name}_{kind}.npz') for n in C['network'].split('+')];zo=np.load(H/f'data/images_ft2_{name}_{kind}.npz');P_=C[kind];keys=sorted({'_'.join(k.split('_')[:2]) for k in t.files if '_' in k},key=lambda k:tuple(map(int,k.split('_'))));worst=0.;miss=0;n=0
        for key in keys[::STEP]:
            b,j=key.split('_');j=int(j);cos=np.mean([z[key+'_cosine'] for z in zs],0);w=np.mean([z[key+'_weight'] for z in zs],0);old=zs[0][key+'_old'];co=zo[key+'_cosine'];N=int(t[key+'_photographs']);film='%s_own'%key in t.files;own=t[key+'_own'] if film else np.arange(len(cos));P=len(t[key+'_names']) if film else len(cos);g=t[key+'_group'];sun=t[key+'_sun'];yaw=t[key+'_yaw'];be=t['bends'];z_=t['zs']
            if kind=='documents':sets={'all':[np.arange(N)]};plain,sky=(lambda i:terrain(t[key+'_plain'][i],be,z_)),(lambda i:terrain(t[key+'_sky'][i],be,z_))
            else:sets={'six':[np.arange(N) if N<=6 else np.unique(np.rint(np.arange(6)*N/6).astype(int))]};plain,sky=(lambda i:terrain(t[key+'_plain_six'][None],be,z_)),(lambda i:terrain(t[key+'_sky_six'][None],be,z_))
            if film and kind=='documents':
                r=np.random.default_rng([884000,int(b)]);sets['six']=[np.arange(N)] if N<=6 else [np.sort(r.choice(N,6,replace=False)) for _ in range(200)]
            for v,D in sets.items():
                if len(D)>1:          # 200 random choices: the image term is a sum over photographs
                    a,b_,c,p=P_['images'];one=np.array([photos(cos[:,[i]],old,yaw[[i]],[0],sun[[i]],be,w[[i]],own,P,a*6**-p,b_,c) for i in range(N)]);f=P_['terrain sky'];h=[win(P_['both'][0]*f[0]*6**-f[1]*sky(i)+P_['both'][1]*cap(one[i].sum(0),P_['miss']),j) for i in D];n+=1;miss+=abs(np.mean(h)-float(rows[kind,v,'all',b,j]['hit both']))>1e-3;continue
                i=D[0];m=len(i);a,b_,c,p=P_['images'];I=cap(photos(cos[:,i],old,yaw[i],g[i],sun[i],be,w[i],own,P,a*m**-p,b_,c),P_['miss']);f=P_['terrain sky'];S=P_['both'][0]*f[0]*m**-f[1]*sky(i)+P_['both'][1]*I;lab='single' if kind=='documents' else 'six';e=O['single' if lab=='single' else 'view'];E=photos(co[:,i],old,yaw[i],g[i],sun[i],be,np.ones(m),own,P,e[0]/m,e[1],e[2]);q=(6/m)**.5 if lab=='single' else 1.;o=O['output'];Z=o[f'separate {lab}']['T']*q*plain(i)+o[f'separate {lab}']['I']*E
                r=rows[kind,v,'all',b,j]
                for lab_,s in (('both',S),('earlier both',Z),('terrain',o[f'terrain {lab}']['T']*q*plain(i))):n+=1;miss+=win(s,j)!=float(r['hit '+lab_]);worst=max(worst,abs(bits(s,j)-float(r['bits '+lab_])))
        check(f'{name}, {kind}: {n} decisions of three methods agree',miss==0);check('   largest difference of the log loss %.4f bits'%worst,worst<.02)
f=list(csv.DictReader(open(RV/'film.csv')));r={x['block']:x for x in csv.DictReader(open(H/'data/film_cases.csv')) if x['kind']=='documents' and x['photographs']=='six'};a={x['block']:x for x in csv.DictReader(open(H/'data/film_cases.csv')) if x['kind']=='documents' and x['photographs']=='all'};check('film: terrain and earlier pipeline repeat the published numbers of all %d sets'%len(f),all(abs(float(r[x['set']]['hit terrain'])-float(x['six_terrain']))<.006 and abs(float(r[x['set']]['hit earlier both'])-float(x['six_separate']))<.006 and int(float(a[x['set']]['hit terrain']))==int(x['all_terrain']) for x in f))
print('all checks passed' if not bad else f'{bad} checks failed');sys.exit(bool(bad))
