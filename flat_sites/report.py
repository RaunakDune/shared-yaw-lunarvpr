"""Tables of the simulated test and of the Apollo panoramas from archived station scores. NumPy only.  python report.py test|apollo
Station scores: data/dev_test.npz and data/baseline_test.npz (run.py, baseline.py), data/apollo_new.npz and data/apollo_known.npz (apollo.py)."""
import sys,csv,json
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;D=HERE/'data';C=json.loads((HERE/'config.json').read_text())
NAME={'center':'listed position only','far':'no near ground, position search','search':'position search'}
def outcome(z,y,b,e):
    """Unique top choice, log loss in bits, Brier score and confidence."""
    z=np.asarray(z,float);z=z[np.isfinite(z)]*b;p=np.exp(z-np.logaddexp.reduce(z))*(1-e)+e/len(z);top=np.flatnonzero(z>=z.max()-1e-9*max(1,abs(z.max())));return dict(pred=int(top[0]) if len(top)==1 else -1,hit=int(top.tolist()==[y]),bits=float(-np.log2(p[y])),brier=float(p@p+1-2*p[y]),confidence=float(p.max()))
def boot(x,region,site,rng,n=20000,whole=False):
    """Mean and 95% interval of x (or of each column) over stations resampled within regions, or over whole regions."""
    x=np.asarray(x,float);R=np.unique(region);S=np.zeros((n,2))
    cell={r:[(x[(region==r)&(site==s)].sum(),((region==r)&(site==s)).sum()) for s in np.unique(site[region==r])] for r in R}
    if whole:t=np.array([np.sum(cell[r],0) for r in R]);S=t[rng.integers(len(R),size=(n,len(R)))].sum(1)
    else:
        for r in R:c=np.array(cell[r],float);S+=c[rng.integers(len(c),size=(n,len(c)))].sum(1)
    return [float(x.mean())]+[float(v) for v in np.percentile(S[:,0]/S[:,1],[2.5,97.5])]
def save(n,r):
    with open(HERE/f'{n}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in r for k in q)));w.writeheader();w.writerows(r)
def simulated():
    d=np.load(D/'dev_test.npz');X=[]
    for i in range(len(d['site'])):m,v=str(d['method'][i]),str(d['views'][i]);X.append(dict(region=int(d['region'][i]),site=int(d['site'][i]),arm=str(d['arm'][i]),views=v,method=NAME[m],position_error=round(float(d['error'][i]),1) if m=='search' else '',**outcome(d['score'][i],int(d['site'][i]),*C['output'][f'{m} {v}'])))
    b=np.load(D/'baseline_test.npz');K=list(b['method'])
    for i in range(len(b['site'])):
        for n,o in (('soft_off','soft solver'),('filter_off','trajectory filter'),('soft_sky','soft skyline score')):X.append(dict(region=int(b['region'][i]),site=int(b['site'][i]),arm=str(b['arm'][i]),views='six',method=o,position_error='',**outcome(b['z'][i,K.index(n)],int(b['site'][i]),*b['setting'][list(b['setting_name']).index(n)])))
    save('predictions',X);rng=np.random.default_rng(71421);S=[]
    for arm in ('gear','obs'):
        for v in ('all','six'):
            for m in list(NAME.values())+['soft solver','trajectory filter','soft skyline score']:
                q=[r for r in X if (r['arm'],r['views'],r['method'])==(arm,v,m)]
                if q:S.append(dict(arm={'gear':'equipment in view','obs':'terrain only'}[arm],views=v,method=m,n=len(q),correct=sum(r['hit'] for r in q),**{k:round(float(np.mean([r[k] for r in q])),3) for k in ('bits','brier','confidence')},above_90=sum(r['confidence']>.9 for r in q),above_90_right=sum(r['hit'] for r in q if r['confidence']>.9)));print(S[-1])
    save('summary',S);E=[]
    for arm,a,b_,label in (('gear',('all','position search'),('all','no near ground, position search'),'primary 1'),('gear',('all','position search'),('all','listed position only'),'primary 2'),('gear',('six','position search'),('six','soft solver'),'primary 3'),('gear',('six','position search'),('six','no near ground, position search'),''),('gear',('six','position search'),('six','listed position only'),''),('gear',('six','listed position only'),('six','soft solver'),''),('gear',('all','position search'),('six','position search'),''),
                      ('obs',('all','position search'),('all','no near ground, position search'),''),('obs',('all','position search'),('all','listed position only'),''),('obs',('six','position search'),('six','soft solver'),'')):
        A,B=({(r['region'],r['site']):r for r in X if (r['arm'],r['views'],r['method'])==(arm,*q)} for q in (a,b_));k=sorted(A);assert k==sorted(B);reg,site=np.array(k).T;h=np.array([A[q]['hit']-B[q]['hit'] for q in k]);o=dict(arm=arm,method=f'{a[1]}, {a[0]} views',reference=f'{b_[1]}, {b_[0]} views',role=label,n=len(k),corrected=int((h>0).sum()),broken=int((h<0).sum()))
        for m in ('hit','bits','brier'):
            x=[A[q][m]-B[q][m] for q in k];o[m],o[m+'_low'],o[m+'_high']=boot(x,reg,site,rng);_,o[m+'_region_low'],o[m+'_region_high']=boot(x,reg,site,rng,whole=True)
        E.append(o);print('%-9s %s: %s against %s  %+.1f points [%+.1f, %+.1f], regions [%+.1f, %+.1f]  +%d -%d  bits %+.3f [%+.3f, %+.3f], regions [%+.3f, %+.3f]'%(label,arm,o['method'],o['reference'],*(100*o[z] for z in ('hit','hit_low','hit_high','hit_region_low','hit_region_high')),o['corrected'],o['broken'],*(o[z] for z in ('bits','bits_low','bits_high','bits_region_low','bits_region_high'))))
    save('paired',E)
def apollo():
    X=[]
    for w in ('new','known'):
        f=D/f'apollo_{w}.npz'
        if not f.exists():continue
        d=np.load(f)
        for i in range(len(d['station'])):m,v=str(d['method'][i]),str(d['views'][i]);X.append(dict(set=w,part=str(d['part'][i]),mission=int(d['mission'][i]),panorama=int(d['panorama'][i]),views=v,method=NAME[m],station=int(d['station'][i]),groups=int(d['groups'][i]),usable=int(d['used'][i]),east=float(d['shift'][i][0]),north=float(d['shift'][i][1]),**outcome(d['score'][i],int(d['station'][i]),*C['output'][f'{m} {v}'])))
    save('apollo',X);S=[]
    for lab,f in (('Apollo 11 and 12',lambda r:r['set']=='new' and r['mission'] in (11,12)),('Apollo 14, decoys',lambda r:r['part']=='region' and r['mission']==14),('Apollo 14, own stations',lambda r:r['part']=='traverse'),('Apollo 15 and 17, new',lambda r:r['part']=='mission'),('All 29 new panoramas',lambda r:r['set']=='new' and r['part']!='traverse'),('Apollo 15, known',lambda r:r['set']=='known' and r['mission']==15),('Apollo 16, known',lambda r:r['set']=='known' and r['mission']==16),('Apollo 17, known',lambda r:r['set']=='known' and r['mission']==17),('All 52 known panoramas',lambda r:r['set']=='known')):
        for v in ('all','six'):
            for m in NAME.values():
                q=[r for r in X if f(r) and r['views']==v and r['method']==m]
                if q:S.append(dict(film=lab,views=v,method=m,n=len(q),correct=sum(r['hit'] for r in q),**{k:round(float(np.mean([r[k] for r in q])),3) for k in ('bits','brier','confidence')}))
            if any(s['film']==lab and s['views']==v for s in S):print('%-26s %-4s'%(lab,v),' | '.join('%s %d/%d %.2f'%(s['method'],s['correct'],s['n'],s['bits']) for s in S if s['film']==lab and s['views']==v))
    save('apollo_summary',S)
if __name__=='__main__':dict(test=simulated,apollo=apollo)[sys.argv[1]]()
