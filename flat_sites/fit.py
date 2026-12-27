"""Choices made on simulation.  python fit.py scan | write name=value... | calibrate
scan       table of the settings tried one at a time on the six training regions (gear arm, position search)
write      config.json with the chosen settings       calibrate  output multiplier and safety share of every method from the calibration regions"""
import sys,json
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;D=HERE/'data';METHODS=('center','far','search');VIEWS=('all','six')
def scale(z,y,b,e):
    z=np.asarray(z,float)*b;p=np.exp(z-z.max(1,keepdims=True));p=p/p.sum(1,keepdims=True)*(1-e)+e/z.shape[1];return p
if __name__=='__main__':
    if sys.argv[1]=='scan':
        out=[]
        for f in sorted(D.glob('dev_scan*.npz')):
            d=np.load(f);r=[f.stem[9:]]
            for w in VIEWS:k=(d['views']==w)&(d['method']=='search')&(d['arm']=='gear');r+=[int(d['hit'][k].sum()),int(k.sum()),round(float(d['bits'][k].mean()),3)]
            out.append(r)
        import csv
        with open(HERE/'scan.csv','w',newline='') as h:w=csv.writer(h);w.writerow(['setting','all_correct','n','all_bits','six_correct','n','six_bits']);w.writerows(out)
        for r in out:print(r)
    elif sys.argv[1]=='write':
        s=dict(s0=.07,s1=.4,tau=.4,big=8.,cut=20.,a=.15,psi=1.5,iter=2,eps=.05);s.update({k:float(v) for k,v in (a.split('=') for a in sys.argv[2:])});(HERE/'config.json').write_text(json.dumps(dict(settings=s),indent=1)+'\n');print(s)
    else:
        c=json.loads((HERE/'config.json').read_text());d=np.load(D/'dev_calibration.npz');c['output']={}
        for m in METHODS:
            for w in VIEWS:
                k=(d['views']==w)&(d['method']==m)&(d['arm']=='gear');z,y=d['score'][k],d['site'][k];best=min((float(-np.log2(scale(z,y,b,e)[np.arange(len(y)),y]).mean()),b,e) for b in np.geomspace(.02,4,47) for e in (0,.01,.02,.05,.1,.2));c['output'][f'{m} {w}']=[round(best[1],4),best[2]];print(m,w,'%d/%d'%(d['hit'][k].sum(),k.sum()),'bits before %.3f after %.3f'%(d['bits'][k].mean(),best[0]),best[1:])
        (HERE/'config.json').write_text(json.dumps(c,indent=1)+'\n')
