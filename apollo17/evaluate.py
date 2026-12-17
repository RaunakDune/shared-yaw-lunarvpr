"""Regenerate Apollo 17 tables using NumPy only."""
import csv,hashlib,itertools,json
from pathlib import Path
import numpy as np
for line in Path("freeze.sha256").read_text().splitlines():
    h,name=line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
d=np.load("validation.npz")
info={r['frame']:r for r in map(json.loads,open('calibration.jsonl'))}
y=d['station'];sites=d['sites'];has=d['has'];raw=d['raw']
assert len(set(d['frame']))==len(y)
assert len(sites)==11 and set(y)<=set(sites)
def predictions(k):
    prefix=k.split('_')[0]
    pred=sites[d[k].argmax(1)].astype('U16')
    pred[d[prefix+'_vis']<.1]='abstain'
    return pred
nom=predictions('nominal'); film=predictions('film')
combined=nom.copy();combined[has]=film
def write(name,rows):
    with open(name+'.csv','w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def describe(k,p,t):
    acc=p==t
    return dict(method=k,n=len(t),hits=acc.sum(),abstain=sum(p=='abstain'),recall=100*acc.mean(),macro=100*np.mean([acc[t==s].mean() for s in np.unique(t)]))
rows=[describe('film',film,y[has]),describe('processed_matched',nom[has],y[has]),describe('film_fixed',predictions('film_fixed'),y[has]),describe('processed_all',nom,y),describe('fallback',combined,y)]
write('summary',rows)
for a in rows:print(a)
def paired(a,b,t):
    delta=(a==t).astype(int)-(b==t)
    z=np.array([delta[t==s].sum() for s in np.unique(t)])
    perms=np.array(list(itertools.product([-1,1],repeat=len(z))))
    print('gained, lost, station wins/ties/losses, paired sign flip',sum(delta>0),sum(delta<0),sum(z>0),sum(z==0),sum(z<0),np.mean(abs(perms@z)>=abs(z.sum())))
paired(film,nom[has],y[has])
write('stations',[dict(station=s,total=sum(y==s),raw=raw[y==s].sum(),fits=sum(y[has]==s),film_hits=sum((film==s)&(y[has]==s)),nominal_matched=sum((nom[has]==s)&(y[has]==s)),nominal_all=sum((nom==s)&(y==s)),combined=sum((combined==s)&(y==s))) for s in sites])
details=[];residual=[];pitch=[]
for i,x in enumerate(d['frame']):
    r=info[x]
    if has[i]:
        X=np.c_[r['mm'],np.ones(len(r['mm']))]; Y=np.array(r['pixels'])
        assert np.allclose(np.linalg.lstsq(X,Y,rcond=None)[0].T,r['matrix'])
        for j in range(len(X)):
            sel=np.arange(len(X))!=j
            err=np.linalg.norm(X[j]@np.linalg.lstsq(X[sel],Y[sel],rcond=None)[0]-Y[j])
            assert abs(err-r['residual'][j])<1e-5
            residual.append(err)
        pitch.append(10*np.mean(np.linalg.svd(np.array(r['matrix'])[:,:2],compute_uv=False)))
    details.append(dict(frame=x,station=y[i],processed=nom[i],raw_available=raw[i],calibrated=has[i],film=combined[i] if has[i] else '',marks=len(r.get('mm',[])),pitch_px=pitch[-1] if has[i] else '',median_residual=np.median(r['residual']) if has[i] else ''))
write('frames',details)
print('scans, fits, marks, pitch quantiles, error quantiles',raw.sum(),has.sum(),len(residual),np.percentile(pitch,[10,50,90]),np.percentile(residual,[50,90]))

ctrl=np.load("controls.npz")
results=[]
for key in ["scan_center","grid_center","rectified49"]:
    pred=sites[ctrl[key].argmax(1)].astype("U16")
    pred[ctrl[key+"_vis"]<.1]="abstain"
    results.append(describe(key,pred,y[has]))
    print(results[-1])
write("same_scan",results)
