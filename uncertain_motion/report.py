"""Tables from the archived station logits. NumPy only. python report.py"""
import numpy as np,csv,hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;DATA=HERE/'data'
SOUTH=list(range(201,213));APOLLO=[15,16,17]
PRIMARY=('filter_dense','soft_dense')
PAIRS=[(a+m,b) for m in ['dense','fusion'] for a,b in [('filter_','soft_'+m),('filter_','soft_frozen_'+m),('filter_','skyline'),('filter_','skyline_frozen'),('filter_','single'),('filter_','rigid_'+m),('filter_','noview_'+m),('filter_','nolink_'+m),('filter_','nodrift_'+m),('filter_','noslack_'+m),('filter_','reversed_'+m)]]+[('filter_perfect','soft_perfect'),('filter_perfect','filter_dense'),('filter_gyro','filter_dense'),('filter_fusion','filter_dense'),('soft_dense','skyline')]
def summary(z,t):
    p=np.exp(z-z.max());p/=p.sum();u=(p>=p.max()*(1-1e-9)).sum()==1;pred=int(p.argmax()) if u else -1
    q=z-z.max();q-=np.log(np.exp(q).sum())
    return dict(pred=pred,hit=int(pred==t),tie=int(not u),bits=float(-q[t]/np.log(2)),brier=float(p@p+1-2*p[t]),confidence=float(p.max()))
def load(ms):
    o=[]
    for m in ms:
        d=np.load(DATA/f'scores{m}.npz')
        for i in range(len(d['z'])):
            for k,z in zip(d['method'],d['z'][i]):
                o.append(dict(block=m,arm=int(d['arm'][i]),group=int(d['group'][i]),station=int(d['station'][i]),sun=round(float(d['sun'][i]),2),views=int(d['views'][i]),connected=int(d['connected'][i]),method=str(k),**summary(z,int(d['station'][i]))))
    return o
def save(n,r):
    with open(HERE/f'{n}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def paired(x,a,b,rng,n=20000):
    key=lambda v:(v['block'],v['arm'],v['group']);A={key(v):v for v in x if v['method']==a};B={key(v):v for v in x if v['method']==b}
    if not A or not B:return []
    assert A.keys()==B.keys();out=[];K=sorted(A);gain=sum(A[k]['hit']>B[k]['hit'] for k in K);lost=sum(A[k]['hit']<B[k]['hit'] for k in K)
    blocks=sorted({k[0] for k in K});draws=None
    D={j:np.array([A[k][j]-B[k][j] for k in K],float) for j in ['hit','bits','brier']};st=np.array([A[k]['station'] for k in K]);bl=np.array([k[0] for k in K])
    boot={j:np.zeros((n,2)) for j in D}
    for m in blocks:         # whole stations, with every light and arm, resampled within a block or mission
        u=np.unique(st[bl==m]);w=rng.integers(len(u),size=(n,len(u)))
        for j in D:
            v=np.array([[D[j][(bl==m)&(st==s)].sum(),((bl==m)&(st==s)).sum()] for s in u]);boot[j]+=v[w].sum(1)
    for j in D:
        lo,hi=np.percentile(boot[j][:,0]/boot[j][:,1],[2.5,97.5]);out.append(dict(method=a,reference=b,metric=j,n=len(K),delta=float(D[j].mean()),lo=float(lo),hi=float(hi),corrected=gain,broken=lost))
    return out
def tables(ms,name,rng):
    x=load(ms);S=[];E=[];arms=[('fixed eye',(0,)),('moving eye',(1,)),('both',(0,1))] if ms[0]>100 else [('film',(0,))]
    for lab,arm in arms:
        y=[v for v in x if v['arm'] in arm];cuts=[('all',y)]+[(str(m),[v for v in y if v['block']==m]) for m in ms]
        if ms[0]>100:cuts+=[(f'sun {s}',[v for v in y if v['sun']==s]) for s in sorted({v['sun'] for v in y})]
        for c,g in cuts:
            for k in dict.fromkeys(v['method'] for v in g):
                h=[v for v in g if v['method']==k];S.append(dict(area=name,arm=lab,subset=c,method=k,n=len(h),correct=sum(v['hit'] for v in h),ties=sum(v['tie'] for v in h),blind=sum(v['views']==0 for v in h),**{j:float(np.mean([v[j] for v in h])) for j in ['bits','brier','confidence']}))
        for a,b in PAIRS:E+=[dict(area=name,arm=lab,**r) for r in paired(y,a,b,rng)]
    return x,S,E
if __name__=='__main__':
    rng=np.random.default_rng(65831);P=[];S=[];E=[]
    for ms,n in [(SOUTH,'south 83'),(APOLLO,'Apollo')]:
        if not all((DATA/f'scores{m}.npz').exists() for m in ms):print('missing',n);continue
        x,s,e=tables(ms,n,rng);P+=x;S+=s;E+=e
    save('predictions',P);save('summary',S);save('paired',E)
    for s in S:
        if s['subset']=='all':print('%-9s %-10s %-22s %3d/%d ties %2d bits %.3f brier %.3f conf %.2f'%(s['area'],s['arm'],s['method'],s['correct'],s['n'],s['ties'],s['bits'],s['brier'],s['confidence']))
    for e in E:
        if e['metric']!='brier':print('%-9s %-10s %-15s vs %-20s %-5s %+.3f [%+.3f, %+.3f] corrected %d broken %d'%(e['area'],e['arm'],e['method'],e['reference'],e['metric'],e['delta'],e['lo'],e['hi'],e['corrected'],e['broken']))
