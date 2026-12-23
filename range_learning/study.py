"""Frozen comparison and simulation calibration. Run from range_learning/."""
import sys,contextlib,csv
sys.path.insert(0,'../contrast')
from compare import inputs,train,test,missions,save,np,Path,json,hashlib,logp,pool
near_test=[2,4,6,8,10,11]
keys=['sky','previous','equal','range','info','reconstruct','fixed','strong','shuffle','cell','distant']
def load(m):
    with contextlib.chdir('../contrast'):P,_,g,y=inputs(m)
    a=np.load(f'pose{m}.npz')
    assert np.array_equal(a['groups'],np.concatenate(g))
    return P[...,0],g,y,{k:a[k].astype(float) for k in a.files}

def predict(data,key,w,t):
    sky,g,y,d=data
    x=2*sky if key=='sky' else 2*sky+w*d[key]
    f=np.logaddexp.reduce(x,2)
    f[sky.max((1,2))<=0]=0
    return logp(t*pool(f,g))

def fit():
    sets=[load(m) for m in train]
    out={}
    for key in keys:
        grid=[]
        for w in ([0] if key=='sky' else [.5,1,2,4,8,16,32]):
            for t in [.25,.5,1.,2.]:
                loss=np.mean([-np.diag(predict(s,key,w,t)).mean()/np.log(2) for s in sets])
                grid.append((float(loss),w,t))
        out[key]=min(grid)
    return out

def errors(m,local=False):
    if local:
        d=np.load(f'local{m}.npz')
        xy=d['truth'][:,[0,2]]
    else:
        d=np.load(f'pose{m}.npz')
        xy=np.load(f'../panorama/pset{m}.npz')['truth'][:,0,5:7]
    for k in keys:
        if k in ['sky','fixed']:p=xy*0
        else:
            a=d[k+'_c']
            p=(a[:,0] if local else a[np.arange(12),np.arange(12)])[:,[0,2]]
        for j,(e,c) in enumerate(zip(np.linalg.norm(p-xy,axis=1),np.linalg.norm(xy,axis=1))):
            yield dict(region=m,local=int(local),group=j,method=k,center=c,error=e)

def evaluate(cfg):
    rows=[];geometry=[]
    for m in near_test:geometry.extend(errors(m,True))
    for m in test+missions:
        data=load(m)
        if m in test:geometry.extend(errors(m))
        for mode in keys+['same_'+k for k in ('previous','equal','range','info','shuffle','distant','cell')]+(['regional'] if m in missions else []):
            key=mode.removeprefix('same_')
            _,w,t=cfg[mode if mode in cfg else 'reconstruct']
            z=predict(data,key,w,t)
            decision=z.argmax(1)
            decision[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
            for i,s in enumerate(data[2]):
                rows.append(dict(region=m,method=mode,index=i,truth=s,pred=decision[i],
                    hit=int(decision[i]==s),bits=-z[i,s]/np.log(2),confidence=np.exp(z[i]).max(),
                    brier=((np.exp(z[i])-np.eye(len(z[i]))[s])**2).sum()))
    save('predictions',rows)
    save('position',geometry)
    summary=[]
    for mode in dict.fromkeys(r['method'] for r in rows):
        for regions in [test,[15],[16],[17],missions]:
            rs=[r for r in rows if r['region'] in regions and r['method']==mode]
            if rs:summary.append(dict(method=mode,regions='-'.join(map(str,regions)),hits=sum(r['hit'] for r in rs),
                **{k:np.mean([r[k] for r in rs]) for k in ['bits','confidence','brier']}))
    save('summary',summary)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        c=fit()
        print(c)
        Path('config.json').write_bytes((json.dumps(c,indent=2)+'\n').encode())
    else:
        for line in Path('freeze.sha256').read_text().splitlines():
            h,f=line.split('  ')
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
        evaluate(json.load(open('config.json')))
