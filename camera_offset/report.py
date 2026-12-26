"""Tables from the archived station logits. NumPy only. python report.py"""
import numpy as np,csv,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;DATA=HERE/'data';CFG=json.loads((HERE/'config.json').read_text())
SOUTH=list(range(401,413));APOLLO=[15,16,17]
def setting(k):
    if k=='soft_archived':return 1.,0.
    c=CFG[k if k in CFG else {'filter_perfect':'filter_off','soft_perfect':'soft_off'}.get(k,'_'.join(k.split('_')[:2]))];return c['a'],c['eps']
PRIMARY=[('filter_off','filter_rot'),('filter_off','soft_off')]
PAIRS=PRIMARY+[('filter_off',b) for b in ('soft_rot','soft_archived','soft_sky','filter_none','rigid_off','rigid_rot','filter_off_noview','filter_off_reversed')]+[('soft_off','soft_rot'),('soft_off','soft_sky'),('rigid_off','rigid_rot'),('filter_rot','filter_none'),('filter_rot','filter_rot_reversed'),('filter_perfect','filter_off'),('filter_perfect','soft_perfect')]
def summary(z,t,a=1.,eps=0.):
    q=a*z;p=np.exp(q-q.max());p/=p.sum();p=(1-eps)*p+eps/len(p);u=(z>=z.max()-1e-9*max(1,abs(z.max()))).sum()==1;pred=int(z.argmax()) if u else -1
    return dict(pred=pred,hit=int(pred==t),tie=int(not u),bits=float(-np.log2(p[t])),brier=float(p@p+1-2*p[t]),confidence=float(p.max()))
def load(ms,tag=''):
    o=[]
    for m in ms:
        d=np.load(DATA/f'scores{m}{tag}.npz')
        for i in range(len(d['z'])):
            for k,z in zip(d['method'],d['z'][i]):
                k=str(k);o.append(dict(block=m,focal=tag or 'exact',arm=int(d['arm'][i]),group=int(d['group'][i]),station=int(d['station'][i]),sun=round(float(d['sun'][i]),2),views=int(d['views'][i]),connected=int(d['connected'][i]),method=k,**summary(z,int(d['station'][i]),*setting(k))))
    return o
def save(n,r):
    with open(HERE/f'{n}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def paired(x,y,a,b,rng,n=20000):
    key=lambda v:(v['block'],v['arm'],v['group']);A={key(v):v for v in x if v['method']==a};B={key(v):v for v in y if v['method']==b}
    if not A or not B:return []
    assert A.keys()==B.keys();K=sorted(A);D={j:np.array([A[k][j]-B[k][j] for k in K],float) for j in ('hit','bits','brier')};st=np.array([A[k]['station'] for k in K]);bl=np.array([k[0] for k in K]);boot={j:np.zeros((n,2)) for j in D}
    for m in np.unique(bl):          # whole stations, with every light and arm, resampled within a block or mission
        u=np.unique(st[bl==m]);w=rng.integers(len(u),size=(n,len(u)))
        for j in D:v=np.array([[D[j][(bl==m)&(st==s)].sum(),((bl==m)&(st==s)).sum()] for s in u]);boot[j]+=v[w].sum(1)
    out=[]
    for j in D:lo,hi=np.percentile(boot[j][:,0]/boot[j][:,1],[2.5,97.5]);out.append(dict(method=a,reference=b,metric=j,n=len(K),delta=float(D[j].mean()),lo=float(lo),hi=float(hi),corrected=int((D['hit']>0).sum()),broken=int((D['hit']<0).sum())))
    return out
def group(x,area,lab,ms):
    S=[];cuts=[('all',x)]+[(str(m),[v for v in x if v['block']==m]) for m in ms]+([(f'sun {s}',[v for v in x if v['sun']==s]) for s in sorted({v['sun'] for v in x})] if ms[0]>100 else [])+[(f'views {a}-{b}',[v for v in x if a<=v['views']<=b]) for a,b in ((0,0),(1,2),(3,4),(5,6))]
    for c,g in cuts:
        for k in dict.fromkeys(v['method'] for v in g):
            h=[v for v in g if v['method']==k];S.append(dict(area=area,arm=lab,subset=c,method=k,n=len(h),correct=sum(v['hit'] for v in h),ties=sum(v['tie'] for v in h),**{j:float(np.mean([v[j] for v in h])) for j in ('bits','brier','confidence')}))
    return S
if __name__=='__main__':
    rng=np.random.default_rng(71123);P=[];S=[];E=[]
    if (DATA/'scores412.npz').exists():
        x=load(SOUTH);P+=x
        for lab,arm in [('moving camera',(1,)),('fixed camera',(0,)),('both',(0,1))]:
            y=[v for v in x if v['arm'] in arm];S+=group(y,'south 80',lab,SOUTH)
            for a,b in PAIRS:E+=[dict(area='south 80',arm=lab,**r) for r in paired(y,y,a,b,rng)]
    if (DATA/'scores17cal.npz').exists():
        F={t:load(APOLLO,t) for t in ('nom','cal')}
        for t,lab in [('cal','calibrated focal length'),('nom','archived focal length')]:
            P+=F[t];S+=group(F[t],'Apollo',lab,APOLLO)
            for a,b in PAIRS:E+=[dict(area='Apollo',arm=lab,**r) for r in paired(F[t],F[t],a,b,rng)]
        for a in ('soft_sky','filter_none','soft_rot','soft_off','filter_rot','filter_off'):E+=[dict(area='Apollo',arm='calibrated against archived focal length',**r) for r in paired(F['cal'],F['nom'],a,a,rng)]
    save('predictions',P);save('summary',S);save('paired',E)
    for s in S:
        if s['subset']=='all':print('%-9s %-24s %-20s %3d/%d ties %2d bits %.3f brier %.3f conf %.2f'%(s['area'],s['arm'],s['method'],s['correct'],s['n'],s['ties'],s['bits'],s['brier'],s['confidence']))
    for e in E:
        if e['metric']!='brier' and e['arm']!='both':print('%-9s %-24s %-14s vs %-20s %-5s %+.3f [%+.3f, %+.3f] corrected %d broken %d'%(e['area'],e['arm'][:24],e['method'],e['reference'],e['metric'],e['delta'],e['lo'],e['hi'],e['corrected'],e['broken']))
