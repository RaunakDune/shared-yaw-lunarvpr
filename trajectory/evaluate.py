import csv,json,sys,hashlib
import numpy as np
from pathlib import Path
def load(m,mode,fine=False):
    tag=str(m)+mode
    d=np.load('int'+tag+('fine' if fine else '')+'.npz')
    for r in json.load(open('meta'+tag+'.json')):
        z=sum((d[k] for k in r['keys']),np.zeros((5,len(r['old']))))
        yield r,z
def stats(z,t):
    p=np.exp(z-z.max());p/=p.sum()
    pred=int(p.argmax()) if (p==p.max()).sum()==1 else -1
    return dict(pred=pred,hit=int(pred==t),bits=-np.log2(p[t]),brier=(p@p+1-2*p[t]),confidence=p.max())
def fit():
    cfg={}
    for modes in [['single'],['dense','fusion4']]:
        def loss(ms,i,a):
            return np.mean([stats(z[i]*a,r['station'])['bits'] for m in ms for mode in modes for r,z in load(m,mode)])
        i=min(range(5),key=lambda j:loss([0,1],j,1/np.sqrt(6)))
        a=min([.125,.25,.5,1,2,4],key=lambda v:loss([2],i,v))
        cfg[modes[0]]=[i,a]
    return cfg
def rows(ms,cfg,pilot=False):
    for m in ms:
        for mode in (['single','perfect'] if pilot else ['single','dense'] if m>=15 else ['single','perfect','fusion4','dense']):
            i,a=cfg['single' if mode=='single' else 'dense']
            for r,z in load(m,mode):
                for name,s in [('old',np.array(r['old'])),('joint',a*z[i])]:
                    yield dict(block=m,group=r['group'],station=r['station'],sun=r['sun'],method=name+'_'+mode,
                        segments=len(r['keys']),**stats(s,r['station']))
def save(f,rows):
    with open(f+'.csv','w',newline='') as o:
        w=csv.DictWriter(o,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def report(data):
    for method in sorted(set(r['method'] for r in data)):
        x=[r for r in data if r['method']==method]
        print(method,sum(r['hit'] for r in x),len(x),*[round(np.mean([r[k] for r in x]),4) for k in ['bits','brier','confidence']])
def pilot():
    a=list(rows(range(3,7),dict(single=[3,1/np.sqrt(6)],dense=[3,1/np.sqrt(6)]),True))
    save('pilot',a);report(a)
    def arm(k):return np.array([r['hit'] for r in a if r['method']==k],bool)
    lost=arm('old_single')&~arm('old_perfect')
    print('Recovered',arm('joint_perfect')[lost].sum(),'of',lost.sum())
    for mode in ['single','perfect']:
        def preds(f):return [stats(z[3],r['station'])['pred'] for r,z in load(3,mode,f)]
        print(mode,'fine changes',sum(np.array(preds(True))!=preds(False)))
def check():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,p=line.split()
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    cfg=json.load(open('config.json'));assert cfg==fit()
    return cfg
if __name__=='__main__':
    if 'fit' in sys.argv:
        pilot()
        cfg=fit();print(cfg)
        Path('config.json').write_text(json.dumps(cfg))
    else:
        cfg=check();pilot()
        a=list(rows(range(7,11),cfg));b=list(rows(range(15,18),cfg))
        report(a);report(b);save('test',a+b)
