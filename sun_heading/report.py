"""Tables of the simulated test and of the Apollo panoramas from archived station scores. NumPy only.  python report.py test|apollo
Station scores: data/dev_test.npz (run.py), data/apollo_eva2.npz, apollo_new.npz, apollo_known.npz (apollo.py)."""
import sys,csv,json
import numpy as np
from pathlib import Path
SUN=Path(__file__).resolve().parent;D=SUN/'data';C=json.loads((SUN/'config.json').read_text())['output']
NAME=dict(none='position search, no Sun',sun='position search, Sun',listed='listed position, no Sun',listed_sun='listed position, Sun',join='position search, Sun joins groups only',reversed='position search, Sun turned by 180 degrees',exact='position search, true headings')
def mult(m,v):return C[f"{dict(reversed='sun',exact='sun').get(m,m)} {v}"]
def outcome(z,y,b):
    """Unique top choice, log loss in bits, Brier score and confidence."""
    z=np.asarray(z,float);z=z[np.isfinite(z)]*b;p=np.exp(z-np.logaddexp.reduce(z));top=np.flatnonzero(z>=z.max()-1e-9*max(1,abs(z.max())));return dict(pred=int(top[0]) if len(top)==1 else -1,hit=int(top.tolist()==[y]),rank=int((z>z[y]).sum())+1,bits=float((np.logaddexp.reduce(z)-z[y])/np.log(2)),brier=float(p@p+1-2*p[y]),confidence=float(p.max()))
def boot(x,region,site,rng,n=20000,whole=False):
    """Mean and 95% interval of x over stations resampled within regions, or over whole regions."""
    x=np.asarray(x,float);R=np.unique(region);S=np.zeros((n,2));cell={r:[(x[(region==r)&(site==s)].sum(),((region==r)&(site==s)).sum()) for s in np.unique(site[region==r])] for r in R}
    if whole:t=np.array([np.sum(cell[r],0) for r in R]);S=t[rng.integers(len(R),size=(n,len(R)))].sum(1)
    else:
        for r in R:c=np.array(cell[r],float);S+=c[rng.integers(len(c),size=(n,len(c)))].sum(1)
    return [float(x.mean())]+[float(v) for v in np.percentile(S[:,0]/S[:,1],[2.5,97.5])]
def save(n,r):
    with open(SUN/f'{n}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in r for k in q)));w.writeheader();w.writerows(r)
def simulated():
    d=np.load(D/'dev_test.npz');X=[]
    for i in range(len(d['site'])):m,v=str(d['method'][i]),str(d['views'][i]);X.append(dict(region=int(d['region'][i]),site=int(d['site'][i]),links=str(d['links'][i]),views=v,method=m,groups=int(d['groups'][i]),position_error=round(float(d['error'][i]),1) if d['error'][i]>=0 else '',**outcome(d['score'][i],int(d['site'][i]),mult(m,v))))
    rng=np.random.default_rng(82731);S=[]
    for l in ('sparse','full'):
        for v in ('all','six'):
            for m in NAME:
                q=[r for r in X if (r['links'],r['views'],r['method'])==(l,v,m)]
                if q:e=[r['position_error'] for r in q if r['position_error']!=''];S.append(dict(links=l,views=v,method=NAME[m],n=len(q),correct=sum(r['hit'] for r in q),**{k:round(float(np.mean([r[k] for r in q])),3) for k in ('bits','brier','confidence')},above_90=sum(r['confidence']>.9 for r in q),above_90_right=sum(r['hit'] for r in q if r['confidence']>.9),position_error=round(float(np.median(e)),1) if e else ''));print(S[-1])
    save('summary',S);E=[]
    for l,v,a,b,role in (('sparse','all','sun','none','primary 1'),('sparse','all','sun','listed_sun','primary 2'),('sparse','all','none','listed',''),('sparse','all','listed_sun','listed',''),('sparse','all','join','none',''),('sparse','all','sun','join',''),('sparse','all','sun','reversed',''),('sparse','all','exact','sun',''),('sparse','six','sun','none',''),('full','all','sun','none',''),('full','six','sun','none','')):
        A,B=({(r['region'],r['site']):r for r in X if (r['links'],r['views'],r['method'])==(l,v,m)} for m in (a,b));k=sorted(A)
        if not k:continue
        assert k==sorted(B);reg,site=np.array(k).T;h=np.array([A[q]['hit']-B[q]['hit'] for q in k]);o=dict(links=l,views=v,method=NAME[a],reference=NAME[b],role=role,n=len(k),corrected=int((h>0).sum()),broken=int((h<0).sum()))
        for m in ('hit','bits','brier'):x=[A[q][m]-B[q][m] for q in k];o[m],o[m+'_low'],o[m+'_high']=boot(x,reg,site,rng);_,o[m+'_region_low'],o[m+'_region_high']=boot(x,reg,site,rng,whole=True)
        E.append(o);print('%-9s %s links, %s views: %s against %s  %+.1f points [%+.1f, %+.1f], regions [%+.1f, %+.1f]  +%d -%d  bits %+.3f [%+.3f, %+.3f], regions [%+.3f, %+.3f]'%(role,l,v,o['method'],o['reference'],*(100*o[z] for z in ('hit','hit_low','hit_high','hit_region_low','hit_region_high')),o['corrected'],o['broken'],*(o[z] for z in ('bits','bits_low','bits_high','bits_region_low','bits_region_high'))))
    save('paired',E)
    for r in X:r['method']=NAME[r['method']]
    save('predictions',X)
def apollo():
    X=[]
    for w in ('eva2','new','known'):
        f=D/f'apollo_{w}.npz'
        if not f.exists():continue
        d=np.load(f)
        for i in range(len(d['station'])):m,v=str(d['method'][i]),str(d['views'][i]);X.append(dict(set=w,part=str(d['part'][i]),mission=int(d['mission'][i]),panorama=int(d['panorama'][i]),views=v,method=m,station=int(d['station'][i]),groups=int(d['groups'][i]),usable=int(d['used'][i]),east=float(d['shift'][i][0]),north=float(d['shift'][i][1]),heading=round(float(d['heading'][i]),1),**outcome(d['score'][i],int(d['station'][i]),mult(m,v))))
    S=[]
    for lab,f in (('Apollo 12 traverse, unscored, decoys',lambda r:r['set']=='eva2' and r['part']=='region'),('Apollo 12 traverse, unscored, own stations',lambda r:r['set']=='eva2' and r['part']=='own'),('Apollo 11 and 12',lambda r:r['set']=='new' and r['mission'] in (11,12)),('Apollo 14, decoys',lambda r:r['part']=='region' and r['mission']==14),('Apollo 14, own stations',lambda r:r['part']=='traverse'),('Apollo 15 and 17, new',lambda r:r['part']=='mission'),('Apollo 15 to 17, known',lambda r:r['set']=='known')):
        for v in ('all','six'):
            for m in ('none','sun','listed','listed_sun','join','reversed'):
                q=[r for r in X if f(r) and r['views']==v and r['method']==m]
                if q:S.append(dict(film=lab,views=v,method=NAME[m],n=len(q),correct=sum(r['hit'] for r in q),mean_rank=round(float(np.mean([r['rank'] for r in q])),2),**{k:round(float(np.mean([r[k] for r in q])),3) for k in ('bits','brier','confidence')},above_90=sum(r['confidence']>.9 for r in q),above_90_right=sum(r['hit'] for r in q if r['confidence']>.9)))
            t=[s for s in S if s['film']==lab and s['views']==v]
            if t:print('%-42s %-4s'%(lab,v),' | '.join('%s %d/%d %.2f'%(s['method'],s['correct'],s['n'],s['bits']) for s in t))
    save('apollo_summary',S)
    for r in X:r['method']=NAME[r['method']]
    save('apollo',X)
if __name__=='__main__':dict(test=simulated,apollo=apollo)[sys.argv[1]]()
