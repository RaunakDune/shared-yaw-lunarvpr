"""Simulation fit, verification and evaluation. Run from geograph/."""
from data import *
import hashlib,json,csv
lock=Path('freeze.sha256')
methods=['pivot','zero','infinite','average','single','shuffled','full']
weights=[0.,.25,.5,1.,2.,4.]

def verify():
    for line in lock.read_text().splitlines():
        h,f=line.split()
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError(f)

def prior(record,beta):
    v,n,_,_,_=record
    return np.stack([unary(a,k,beta) for a,k in zip(v,n)])

def train():
    assert not lock.exists()
    batches=[[make(m,s) for m in [0,2,4,6]] for s in (False,True)]
    a=sum(batches,[])
    y=np.concatenate([r[-1] for r in a])
    beta=float(p.calibrate(np.concatenate([marginal(prior(r,1)) for r in a]),y))
    zero=float(p.calibrate(np.concatenate([r[2] for r in a]),y))
    loss={}
    for w in weights:
        loss[w]=[]
        for cases in batches:
            values=[]
            for r in cases:
                z,k,res=beliefs(prior(r,beta),r[3],w)
                values.extend(e.score(marginal(z),r[-1])[:,1])
            loss[w].append(float(np.mean(values)))
        print(w,loss[w],flush=True)
    best=min(weights[1:],key=lambda x:sum(loss[x]))
    cfg=dict(beta=beta,zero=zero,weight=best,loss=loss)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def predict(m,r,cfg):
    v,n,zero,E,y=r
    U=prior(r,cfg['beta'])
    outputs={'pivot':marginal(U),'zero':zero*cfg['zero']}
    diagnostics={}
    for key in methods[2:]:
        edges=shuffled(E,len(y),m) if key=='shuffled' else E
        z,it,err=beliefs(U,edges,cfg['weight'],{'average':1,'infinite':2}.get(key,0),key=='single')
        outputs[key]=marginal(z)
        diagnostics[key]=(it,float(err))
    return outputs,diagnostics,U,z

def run(tag):
    verify()
    cfg=json.loads(Path('config.json').read_text())
    rows=[];data=[];archive={};diagnostics={}
    for m in ([15,16,17] if tag=='apollo' else [1,3,5,7]):
        r=make(m,tag=='split')
        v,n,zero,E,y=r
        scores,diag,U,Z=predict(m,r,cfg)
        diagnostics[m]=diag
        a={k:e.score(z,y) for k,z in scores.items()}
        print(m,{k:int(v[:,0].sum()) for k,v in a.items()},diag['full'],flush=True)
        for j,t in enumerate(y):
            row=dict(region=m,group=j,station=t,photos=n[j],degree=sum(j in ij for ij in E))
            for k,z in scores.items():
                row[k]=z[j].argmax() if sum(z[j]==z[j].max())==1 else -1
                row[k+'_confidence']=a[k][j,3]
            row['offset']=Z[j].reshape(-1,5)[row['full']].argmax()
            rows.append(row)
        archive.update({f'{k}{m}':s for k,s in scores.items()})
        archive[f'edges{m}']=np.array(list(E))
        archive[f'potential{m}']=np.stack(list(E.values()))
        archive[f'unary{m}']=U
        archive[f'belief{m}']=Z
        data.append((a,y))
    np.savez_compressed(tag+'.npz',**archive)
    Path(tag+'_iterations.json').write_bytes((json.dumps(diagnostics,indent=2)+'\n').encode())
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    e.show(tag,{('sky' if k=='zero' else k):np.concatenate([a[k] for a,y in data]) for k in methods})
    for k in methods[:-1]:e.paired(data,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:
        for tag in sys.argv[1:] or ['simulation','split','apollo']:
            assert tag in ('simulation','split','apollo')
            run(tag)
