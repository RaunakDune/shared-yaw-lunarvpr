# Numerical convergence of the filter with fixed parameters. python converge.py FIT.json
from fit import *
FINE={'base':GRID,'N1440':dict(GRID,N=1440),'tilt13 half step':dict(GRID,np_=13,nr=13,dp=.15,dr=.3),'tilt11 same step':dict(GRID,np_=11,nr=11)}
def job(a):
    m,arm,i,q,name=a;g=FINE[name.split('/')[0]];bank,rows=simulated(m,arm);r=rows[i]
    if not r['V'].any():return None
    pr,f=scores(bank,r,g);E=emission(pr,f,q['b'],(q['sy'],q['st'],2*q['st']),g);o=[]
    for mode in ['dense','fusion','single']:
        L=links_for(m,arm,i,mode) if '/' not in name else motion(r,mode,nodes=int(name.split('/')[1]))
        o.append(evidence(pr,E,np.exp(q['b']*(q['c']-32)),L,g))
    return np.array(o)
if __name__=='__main__':
    q=json.loads(Path(sys.argv[1]).read_text())['params']['linked'];S=[(m,arm,i) for m in [101,103,105,107] for arm in (0,1) for i in range(1,16,3)]
    ref=None;t=np.array([i//2 for *_,i in S])
    with Pool(int(os.environ.get('P','28'))) as p:
        for name in list(FINE)+['base/9','base/1']:
            s=time.time();z=p.map(job,[(*x,q,name) for x in S],chunksize=1);k=[j for j,x in enumerate(z) if x is not None];Z=np.array([z[j] for j in k]);y=t[k]
            if ref is None:ref=Z
            pz=Z-Z.max(2,keepdims=True);rz=ref-ref.max(2,keepdims=True)
            print(name,'n',len(k),'bits dense/fusion/single',[round(float(np.mean([nats(x[c],u) for x,u in zip(Z,y)])),3) for c in range(3)],'hits',[int((Z[:,c].argmax(1)==y).sum()) for c in range(3)],
                'changed decisions',[int((Z[:,c].argmax(1)!=ref[:,c].argmax(1)).sum()) for c in range(3)],'median |margin change|',[round(float(np.median(np.abs((pz-rz)[:,c]).max(1))),2) for c in range(3)],round(time.time()-s),'s',flush=True)
