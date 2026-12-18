"""Simulation-only fit, then replay frozen graph and continuous adjustment."""
from geo_fit import *
import csv
modes=['fixed','least','full']
widths=[.008,.018,.04]
weights=[0.,1.,3.,8.,16.]
lock=Path('freeze.sha256')

def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError(name)

def calibrate():
    assert not lock.exists()
    curves={}
    for sd in widths:
        labs=[];angles=[]
        for split in [False,True]:
            out=[]
            for m in [0,2,4,6]:
                s=Scene(m,split)
                delta,geo,_=evaluate(s,sd,['full'])
                angles.append(geo['full']['ray'])
                out.append([e.score(logits(marginal(s.Z),delta['full'],w),s.y)[:,1].mean() for w in weights])
            labs.append(np.mean(out,0))
        curves[sd]=dict(loss=np.mean(labs,0).tolist(),ray=float(np.median(angles)))
        print(sd,curves[sd],flush=True)
    sd,k=min(((sd,k) for sd in widths for k in range(1,len(weights))),key=lambda z:curves[z[0]]['loss'][z[1]])
    Path('config.json').write_bytes((json.dumps(dict(width=sd,weight=weights[k],curves=curves),indent=2)+'\n').encode())

def run(tag):
    verify()
    config=json.load(open('config.json'))
    sd,w=config['width'],config['weight']
    rows=[];summary={};networks={};data=[]
    split=tag=='split'
    for m in ([15,16,17] if tag=='apollo' else [1,3,5,7]):
        create(m,split)
        s=Scene(m,split)
        delta,stats,errors=evaluate(s,sd,modes)
        z=dict(pivot=marginal(s.U),single=marginal(s.S),graph=marginal(s.Z))
        for key in modes:z[key]=logits(z['graph'],delta[key],w)
        y=s.y
        a={k:e.score(v,y) for k,v in z.items()}
        chosen=z['full'].argmax(1)
        obs=s.observations(chosen)
        final=network(s,obs,sd)
        stats['final'],errors['final']=details(s,obs,final,chosen)
        P,T,W,err,reject,loss=final
        trids=np.unique(s.t[s.train])
        testids=np.unique(s.t[~s.train])
        stats['size']=dict(tracks=len(trids),test=len(testids),multi=int(sum(np.bincount(s.t)[testids]>=3)),
                           conflicts=s.conflicts,observations=int(s.train.sum()),edges=s.edges)
        summary[m]=stats
        arrays=dict(points=P,translation=T,rotation=W,cameras=s.cameras,train_ids=trids,
                    test_ids=testids,tracks=s.raw,obs=obs,rejected=reject,residual=err,
                    centers=s.X[s.col(chosen)]+T,states=s.col(chosen),**z)
        arrays.update({'test_'+k:v for k,v in errors.items()})
        networks.update({str(m)+'_'+k:v for k,v in arrays.items()})
        for i,t in enumerate(y):
            row=dict(region=m,group=i,station=t,shift_m=np.linalg.norm(T[i]))
            for k,v in z.items():
                row[k]=v[i].argmax() if sum(v[i]==v[i].max())==1 else -1
                row[k+'_confidence']=a[k][i,3]
            rows.append(row)
        data.append((a,y))
        print(m,{k:int(v[:,0].sum()) for k,v in a.items()},flush=True)
    np.savez_compressed(tag+'.npz',**networks)
    Path(tag+'.json').write_bytes((json.dumps(summary,indent=2,allow_nan=False)+'\n').encode())
    with open(tag+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    e.show(tag,{('sky' if k=='pivot' else k):np.concatenate([a[k] for a,y in data]) for k in z})
    for k in ['graph','single','fixed','least']:e.paired(data,k)
if __name__=='__main__':
    if sys.argv[1:]==['fit']:calibrate()
    else:
        for tag in sys.argv[1:] or ['simulation','split','apollo']:
            assert tag in ['simulation','split','apollo']
            run(tag)
