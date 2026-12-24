"""Run inside dual/. Only fit reads calibration splits for model selection."""
import sys,contextlib
sys.path.insert(0,'../contrast')
from compare import inputs,train,test,missions,save,np,Path,json,hashlib,logp,pool
localtest=[2,4,6,8,10,11]
def load(m):
    with contextlib.chdir('../contrast'):P,_,g,y=inputs(m)
    a=np.load(f'pose{m}.npz')
    assert np.array_equal(a['order'],np.concatenate(g))
    return P,g,y,{k:a[k].astype(float) for k in a.files}

def scores(data,key,w,h):
    P,g,y,d=data
    sky=P[...,0]
    valid=sky.max((1,2))>0
    def reduce(x):return pool(np.logaddexp.reduce(x,2)*valid[:,None],g)
    if key=='sky':return reduce(2*sky)
    model='joint' if key.startswith('joint') else 'dual'
    x=2*(sky+d[model+'_far'])
    base=reduce(x)
    if key=='far':return base
    near=d[key] if key in ['hard','shuffle'] else d[model]
    if key=='hard':near=np.take_along_axis(near,x.argmax(2,keepdims=True),2)
    full=reduce(x+w*near)
    if key=='agree':return scores(data,'dual_gate',w,0)
    if key.endswith('gate'):
        accept=d[model+'_r'][np.arange(len(y)),base.argmax(1)]>h
        return np.where(accept[:,None],full,base)
    return full

def geometry(m,local):
    d=np.load(f'local{m}.npz' if local else f'pose{m}.npz')
    truth=d['truth'][:,[0,2]] if local else np.load(f'../panorama/pset{m}.npz')['truth'][:,0,5:7]
    i=np.arange(len(truth))
    j=0 if local else i
    return truth,{k:d[k][i,j] for k in d.files if k.endswith(('_c','_r'))}

def errors(data,key,h):
    if key=='agree':return errors(data,'dual_gate',0)
    xy,d=data
    if key=='center':p=0
    else:
        model=key.split('_')[0]
        p=d[model+'_c'][:,[0,2]]
        if key=='agree':return scores(data,'dual_gate',w,0)
    if key.endswith('gate'):p=p*(d[model+'_r']>h)[:,None]
    return np.linalg.norm(xy-p,axis=1)

def fit():
    sets=[load(m) for m in train]
    geo=[[geometry(m,l) for m in ms] for l,ms in [(False,train),(True,[7,9])]]
    grid=[]
    for h in [0,.001,.01,.05,.1,.25,.5,1,1e6]:
        ratios=[np.mean([errors(a,'dual_gate',h) for a in group])/np.mean([errors(a,'center',h) for a in group]) for group in geo]
        grid.append((float(np.mean(ratios)),h))
    loss=[]
    for w in [.5,1,2,4,8]:
        v=np.mean([-np.diag(logp(scores(a,'dual',w,0))).mean()/np.log(2) for a in sets])
        loss.append((float(v),w))
    return dict(h=min(grid)[1],w=min(loss)[1],relative_errors=grid,bits=loss)

def evaluate(cfg):
    w,h=cfg['w'],cfg['h']
    rows=[];geo=[];angles=[]
    for local,ms in [(True,localtest),(False,test)]:
        for m in ms:
            a=geometry(m,local)
            for key in ['center','dual','dual_gate','agree','hard','joint','joint_gate','shuffle']:
                for i,e in enumerate(errors(a,key,h)):
                    geo.append(dict(local=int(local),region=m,index=i,method=key,error=e))
    for m in test+missions:
        data=load(m)
        P,g,y,d=data
        if m in test:
            truth=np.load(f'../panorama/pset{m}.npz')['truth'].reshape(-1,9)
            i=np.where(P[...,0].max((1,2))>0)[0];j=i//12
            for key in ['sky','dual','joint']:
                x=P[...,0] if key=='sky' else P[...,0]+d[key+'_far']
                a=P[...,1:] if key=='sky' else d[key+'_angles']
                e=np.abs((a[i,j,x[i,j].argmax(1)]-truth[i,:3]+180)%360-180)
                for idx,(yaw,pitch,roll) in zip(i,e):
                    angles.append(dict(region=m,index=idx,method=key,yaw=yaw,pitch=pitch,roll=roll))
        for key in ['sky','far','dual','dual_gate','agree','hard','joint','joint_gate','shuffle']:
            z=logp(scores(data,key,w,h))
            pred=z.argmax(1)
            pred[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
            for i,s in enumerate(y):
                rows.append(dict(region=m,method=key,index=i,truth=s,pred=pred[i],hit=int(pred[i]==s),
                    bits=-z[i,s]/np.log(2),confidence=np.exp(z[i]).max(),brier=((np.exp(z[i])-np.eye(len(z[i]))[s])**2).sum()))
    save('position',geo);save('predictions',rows);save('angles',angles)
    summary=[]
    for key in dict.fromkeys(r['method'] for r in rows):
        for ms in [test,[15],[16],[17],missions]:
            rs=[r for r in rows if r['region'] in ms and r['method']==key]
            summary.append(dict(method=key,regions='-'.join(map(str,ms)),hits=sum(r['hit'] for r in rs),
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
