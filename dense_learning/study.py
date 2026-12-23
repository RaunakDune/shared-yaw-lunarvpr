import sys,itertools,contextlib
sys.path.insert(0,'../contrast')
from compare import inputs,train,test,missions,save,np,Path,json,hashlib,logp,pool

def signals(m):
    with contextlib.chdir('../contrast'):P,_,g,y=inputs(m)
    d=np.load(f'scores{m}.npz')
    sky=P[...,0]
    ok=sky.max((1,2))>0
    channels={}
    for k in ['raw','match','geometry','render','render_flip']:
        x=d[k].astype(float)
        assert x.shape==(*sky.shape,5) and np.isfinite(x).all()
        channels[k]=x
    return sky,ok,g,y,channels

def scores(data,k,weights):
    sky,ok,g,y,Z=data
    a,b,c,t=weights
    v=Z[k]
    # Dense geometry combines range, surface direction and visibility agreement.
    x=a*sky+b*v[...,0]+c*v[...,1:4].mean(-1)
    x=np.logaddexp.reduce(x,axis=2)
    x[~ok]=0
    return x*t,pool(x*t,g)

def grid():
    for k in ['raw','match','geometry','render']:
        for b in [1,2,4,8,16,32,64]:
            for c in ([1,2,4,8,16,32] if k in ['geometry','render'] else [0]):
                for t in [.25,.5,1,2]:
                    yield k,k,(2,b,c,t)
    for b,c in [(1,0),(0,1)]:
        for gain,t in itertools.product([1,2,4,8,16,32,64],[.25,.5,1,2]):
            yield 'desc' if b else 'field','render',(2,gain*b,gain*c,t)
    for t in [.25,.5,1,2]:
        yield 'sky','render',(2,0,0,t)

def fit():
    sets=[signals(m) for m in train]
    best={}
    for name,k,w in grid():
        cost=[]
        for d in sets:
            y=d[3]
            z=logp(scores(d,k,w)[1])
            cost.append(float(-z[np.arange(len(y)),y].mean()/np.log(2)))
        if name not in best or np.mean(cost)<best[name]['loss']:
            best[name]=dict(head=k,weights=w,loss=float(np.mean(cost)),blocks=cost)
    w=best['render']['weights']
    for name,k,a,b,c in [('flip','render_flip',2,w[1],w[2]),('no_sky_score','render',0,w[1],w[2]),
                          ('no_render','geometry',2,w[1],w[2]),('same_desc','render',2,w[1],0),
                          ('same_match','match',2,w[1],0)]:
        best[name]=dict(head=k,weights=[a,b,c,w[3]])
    return best

def evaluate(cfg):
    rows=[];summary=[];controls=[]
    for m in test+missions:
        d=signals(m)
        g,y=d[2:4]
        extra=np.load(f'scores{m}.npz')
        for k in ['raw','match','geometry','render']:
            hit,n=extra[k+'_pairs']
            e=extra[k+'_error'] if k in ['geometry','render'] else ['']*3
            controls.append(dict(region=m,head=k,hits=hit,total=n,depth=e[0],angular=e[1],opacity=e[2]))
        for name,c in cfg.items():
            x,u=scores(d,c['head'],c['weights'])
            z=logp(u)
            pred=z.argmax(1)
            pred[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
            fp=x.argmax(1)
            fp[(x==x.max(1,keepdims=True)).sum(1)>1]=-1
            for j,s in enumerate(y):
                rows.append(dict(region=m,method=name,index=j,truth=s,pred=pred[j],hit=int(pred[j]==s),
                    bits=-z[j,s]/np.log(2),conf=np.exp(z[j].max()),frames=int((fp[g[j]]==s).sum()),
                    brier=((np.exp(z[j])-np.eye(len(z[j]))[s])**2).sum()))
    for regions in [test,[15],[16],[17],missions]:
        for key in cfg:
            sub=[r for r in rows if r['region'] in regions and r['method']==key]
            summary.append(dict(regions='-'.join(map(str,regions)),method=key,
                hits=sum(r['hit'] for r in sub),frames=sum(r['frames'] for r in sub),
                **{k:np.mean([r[k] for r in sub]) for k in ['bits','conf','brier']}))
    save('results',rows)
    save('summary',summary)
    save('controls',controls)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        cfg=fit()
        Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
        for key,v in cfg.items():print(key,v['weights'],v.get('loss'))
    else:
        for line in Path('freeze.sha256').read_text().splitlines():
            h,f=line.split('  ')
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
        evaluate(json.loads(Path('config.json').read_text()))
