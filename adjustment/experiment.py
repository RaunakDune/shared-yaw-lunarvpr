"""Freeze after simulated fitting. Recompute from the compact candidate archives."""
import numpy as np,sys,hashlib,json,csv
from pathlib import Path
from contextlib import chdir
from bias import s
import solve as opt
p=s.p
e=s.e
lock=Path('freeze.sha256')
offsets=np.array([[0,0],[0,60],[60,0],[0,-60],[-60,0]])

def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError(name)

def calibrate(z,y):
    return p.calibrate(z,y)

def tune():
    grid=[(l,w) for l in [1,4,12] for w in [1,4,10]]
    results=[]
    for m in [0,2,4,6]:
        data=opt.load(m)
        for ids in data[0]:
            scores,_,_=opt.solve_group(data,ids,{'upper':grid},False)
            results.append(np.stack([opt.logits(v) for v in scores.values()])/np.sqrt(len(ids)))
    y=np.tile(np.arange(12),4)
    losses=[]
    for z in np.stack(results,1):
        beta=calibrate(z,y)
        losses.append(e.score(z*beta,y)[:,1].mean()+.0025*beta**2)
    print('tuning',list(zip(grid,np.round(losses,5))),flush=True)
    return grid[np.argmin(losses)]

def model(m,hyper):
    if m>=15:verify()
    data=opt.load(m)
    groups,E,f,links,A,T=data
    grid={'upper':[hyper],'all':[hyper],'lower':[hyper],'zero':[(0,1)]}
    result=[];traces=[];available=[]
    for ids in groups:
        raw,P,c=opt.solve_group(data,ids,grid)
        b={key.split('_')[0]:v for key,v in raw.items()}
        q=dict(sky=b['zero'][:,0],independent=opt.logits(b['zero']),
               rotation=b['upper'][:,0],all=opt.logits(b['all']),lower=opt.logits(b['lower']),
               full=opt.logits(b['upper']))
        result.append({k:v/np.sqrt(len(ids)) for k,v in q.items()})
        best=(b['upper']+opt.prior).argmax(1)
        chosen=next(iter(P.values()))[:,np.arange(len(best)),best]
        traces.append((chosen,best))
        available.append([c[k] for k in ['upper','all','lower']])
    label=p.labels(m,groups)
    info=[]
    for (P,k),ids,y in zip(traces,groups,label):
        ang=P[:,y]
        R=opt.rotations(ang)
        edge=E[ids]
        ray=np.stack([np.broadcast_to(np.arange(96)*5+18-255.5,(len(ids),96)),255.5-edge[...,0],
                      np.broadcast_to(f[ids,None],(len(ids),96))],2)
        v=ray@R
        bearing=np.rad2deg(np.arctan2(v[...,0],v[...,2]))*10
        elev=np.rad2deg(np.arctan2(v[...,1],np.hypot(v[...,0],v[...,2])))
        pred=np.interp(bearing,np.arange(3600),T[5*y+k[y]],period=3600)
        ok=(edge[...,1]>.2)&(edge[...,1].mean(1)[:,None]>=.1)
        err=(elev-pred)[ok]
        info.append([k[y],np.median(err),np.median(abs(err)),np.mean(abs(err)<1)])
    if m<8:
        truth=np.load(f'../panorama/pset{m}.npz')['truth']
        real=truth[:,0,5:7]
        residual=real-offsets[np.array(info)[:,0].astype(int)]
        print('block',m,'known-site position squared errors',np.mean((real**2).sum(1)),np.mean((residual**2).sum(1)))
    return {k:np.stack([r[k] for r in result]) for k in result[0]},label,np.array(info),np.array(available)

def fit():
    if lock.exists():raise ValueError('locked')
    hyper=tune()
    data=[model(i,hyper) for i in [0,2,4,6]]
    y=np.concatenate([a[1] for a in data])
    beta={k:calibrate(np.concatenate([a[0][k] for a in data]),y) for k in data[0][0]}
    Path('config.json').write_bytes((json.dumps(dict(hyper=hyper,beta=beta),indent=2)+'\n').encode())

def report(real):
    cfg=json.loads(Path('config.json').read_text())
    data=[];rows=[]
    for m in ([15,16,17] if real else [1,3,5,7]):
        z,y,info,count=model(m,cfg['hyper'])
        z={k:v*cfg['beta'][k] for k,v in z.items()}
        if real:
            with chdir('../panorama'):
                prev,truth=p.batches(m)
                assert np.array_equal(y,truth)
                b=json.loads(Path('calibration.json').read_text())['12']
                for k in ['sky','pool','free']:
                    i=p.methods.index(k)
                    z['prev_'+k]=prev[0][:,i]*b[i]
            z['fusion']=.5*(z['full']+z['prev_pool'])
        a={k:e.score(v,y) for k,v in z.items()}
        data.append((a,y))
        print(m,'hits',[(k,int(v[:,0].sum())) for k,v in a.items()],'links',count.sum(0),
              'conditional bias/MAE/within1',np.median(info[:,1:],axis=0),flush=True)
        for i,gt in enumerate(y):
            row={'group':m,'sweep':i,'truth':gt}
            for k,u in z.items():
                row[k]=u[i].argmax() if (u[i]==u[i].max()).sum()==1 else -1
            row.update(zip(['offset_at_truth','bias_deg','median_abs_deg','fraction_within_1'],info[i]))
            rows.append(row)
    pooled={k:np.concatenate([a[k] for a,y in data]) for k in a}
    e.show('Apollo' if real else 'simulation',pooled)
    for k in ['independent','rotation','all','lower','sky']+(['prev_pool'] if real else []):
        e.paired(data,k)
    if real:
        with open('apollo.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:fit()
    else:verify()
    if sys.argv[1:]!=['apollo']:report(False)
    if not sys.argv[1:] or sys.argv[1:]==['apollo']:report(True)
