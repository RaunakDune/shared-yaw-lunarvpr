from discover import *
# Replay the same seeded point generator as continuous/labels_check.py.
def identities(m,split,q,step):
    truth=np.load(f'../panorama/pset{m}.npz')['truth']
    frames=axes(m)
    nodes=[];clouds=[]
    for j in range(12):
        obs,P,C,T,_=M.synth(m,j,q[j:j+1],step)
        dx,dz=truth[j,0,5:7]
        A=frames[j]
        center=np.array([dx,1737400+bank['h'+str(m)][j,0],dz])@A
        for start,stop in ([(0,6),(6,12)] if split else [(0,12)]):
            nodes.append((center,A,C[start:stop],T[start:stop],bank['q'+str(m)][j]*.0001))
            clouds.append(P@A+center)
    rng=np.random.default_rng(3077+m+100*split)
    P=np.unique(np.concatenate(clouds),axis=0)
    lookup={}
    for i,node in enumerate(nodes):
        ok,idx,x=projected(P,node)
        rays=b.unit(x+rng.normal(0,.003,x.shape))
        for l in np.where(ok)[0]:lookup[i,idx[l],*rays[l]]=l
    return lookup


def pairs(x):
    n=np.unique(x,axis=0,return_counts=True)[1]
    return (n*(n-1)//2).sum()


lock=Path('freeze.sha256')
grid=[(sd,bonus,gate) for sd in (.012,.032) for bonus in (6.,60.) for gate in (.32,.58)]
weights=[0.,.5,1.,3.,8.,16.]
modes=['links','geometry','static','joint']

def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def planted(m,split,rows):
    step=5 if m//2%2 else 2
    _,q=M.g.synthetic(m,step)
    lookup=identities(m,split,q,step)
    out=np.array([lookup.get(tuple(row),-1) for row in rows])
    assert (out>=0).any()
    return out

def counts(t,y):
    real=y>=0
    return np.array([pairs(np.c_[t[real],y[real]]),pairs(t),pairs(y[real])],int)

def runmodel(data,h,mode):
    s,ids,edges,z,o=data
    return infer(*(a[ids] for a in o),s.i[ids],s.c[ids],edges,len(z),len(s.cameras),h,mode)

def savejson(name,x):
    Path(name+'.json').write_bytes((json.dumps(x,indent=2,allow_nan=False)+'\n').encode())

def calibrate():
    assert not lock.exists()
    results=[]
    for split in [False,True]:
        for m in (0,2,4,6):
            data=inputs(m,split)
            s,ids,_,z,_=data
            y=planted(m,split,s.raw[ids,2:])
            res=[]
            for h in grid:
                r=runmodel(data,h,'joint')
                tp,pred,total=counts(r['label'],y)
                loss=[e.score(logits(z,r['delta'],w),s.y)[:,1].mean() for w in weights]
                res.append([2*tp/(pred+total),*loss])
            results.append(res)
            print('calibrated',m,split,flush=True)
    avg=np.mean(results,0)
    i=int(np.argmax(avg[:,0]))
    k=int(np.argmin(avg[i,2:]))+1
    cfg=dict(params=grid[i],weight=weights[k],grid=grid,weights=weights,
             mean_f1_then_losses=avg.tolist(),regions=results)
    print(grid[i],weights[k],avg[i])
    savejson('config',cfg)


def evaluate(tag):
    verify()
    cfg=json.load(open('config.json'))
    old=np.load('../association/'+tag+'.npz')
    archive={};rows=[];scores=[]
    for m in ([15,16,17] if tag=='apollo' else [1,3,5,7]):
        data=inputs(m,tag=='split')
        s,ids,edges,z,o=data
        key=str(m)+'_'
        np.testing.assert_array_equal(old[key+'raw'],s.raw)
        logits_by_mode=dict(pivot=z,graph=marginal(s.Z),previous=old[key+'previous'],uot=old[key+'uot'])
        def save(k,x):archive[key+k]=x
        save('ids',ids);save('edges',edges);save('raw',s.raw);save('truth',s.y)
        test=~s.train
        def withheld(obs,T,W):return angles(obs[test],*s.arrays(test),T,W)
        save('pivot_error',withheld(o[0],np.zeros((len(z),3)),np.zeros((len(s.cameras),3))))
        for mode in modes:
            result=runmodel(data,cfg['params'],mode)
            logits_by_mode[mode]=logits(z,result['delta'],cfg['weight'])
            for k,v in result.items():
                if mode=='joint' or k in ('delta','label','T','W'):save(mode+'_'+k,v)
            save(mode+'_error',withheld(o[0],result['T'],result['W']))
        chosen=logits_by_mode['joint'].argmax(1)
        obs=s.observations(chosen)
        final=result
        if np.any(chosen!=z.argmax(1)):
            other=np.where((chosen==z.argmax(1))[:,None],np.argsort(-z,axis=1)[:,1:2],z.argmax(1)[:,None])
            final=runmodel((s,ids,edges,z,[obs,s.observations(other[:,0])]),cfg['params'],'joint')
        for k in ('T','W','label','P'):save('final_'+k,final[k])
        save('final_error',withheld(obs,final['T'],final['W']))
        save('centers',s.X[s.col(chosen)]+final['T'])
        if m<8:save('truth_centers',s.truth)
        a={k:e.score(v,s.y) for k,v in logits_by_mode.items()}
        for k,v in logits_by_mode.items():save(k,v)
        for j,y in enumerate(s.y):
            row=dict(region=m,group=j,station=y)
            for k,v in logits_by_mode.items():
                row[k]=v[j].argmax() if sum(v[j]==v[j].max())==1 else -1
                row[k+'_confidence']=a[k][j,3]
            rows.append(row)
        print(tag,m,{k:int(v[:,0].sum()) for k,v in a.items()},flush=True)
        a['full']=a['joint']
        scores.append((a,s.y))
    np.savez_compressed(tag+'.npz',**archive)
    with open(tag+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    e.show(tag,{('sky' if k=='pivot' else k):np.concatenate([a[k] for a,y in scores]) for k in logits_by_mode})
    for k in list(logits_by_mode)[:-1]:e.paired(scores,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:calibrate()
    else:
        for tag in ('simulation','split','apollo'):evaluate(tag)
