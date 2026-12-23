"""Training split calibration and frozen evaluation. NumPy only."""
import sys,contextlib
sys.path.insert(0,'../contrast')
from compare import inputs,train,test,missions,save,np,Path,json,hashlib,logp,pool
modes=['sky','prior','fixed','rotate','translated','weak','shuffle']
def load(m):
    with contextlib.chdir('../contrast'):P,_,g,y=inputs(m)
    a=np.load(f'pose{m}.npz')
    assert np.array_equal(a['groups'],np.concatenate(g))
    d={k:a[k].astype(float) for k in a.files if k!='groups'}
    assert all(np.isfinite(v).all() for v in d.values())
    return P,g,y,d

def score(data,key,weight,t):
    P,g,y,d=data
    sky=P[...,0]
    v=2*sky
    if key!='sky':v+=weight*d[key]
    x=np.logaddexp.reduce(v,2)
    x[sky.max((1,2))<=0]=0
    return logp(t*pool(x,g)),v

def truth(m):
    return np.load(f'../panorama/pset{m}.npz')['truth']

def fit():
    sets=[load(m) for m in train]
    cfg={}
    for k in modes:
        grid=[]
        for w in ([0] if k=='sky' else [.5,1,2,4,8,16,32]):
            for t in [.25,.5,1.,2.]:
                vals=[float(-np.diag(score(d,k,w,t)[0]).mean()/np.log(2)) for d in sets]
                grid.append((float(np.mean(vals)),w,t))
        cfg[k]=min(grid)
    errors={}
    for k in ['translated','weak']:
        errors[k]=float(np.mean([np.linalg.norm(d[3][k+'_c'][np.arange(12),np.arange(12)][:,[0,2]]
                                -truth(m)[:,0,5:7],axis=1).mean() for m,d in zip(train,sets)]))
    best=min(errors,key=errors.get)
    for control in ['shuffle_same','rotate_same','fixed_same']:
        cfg[control]=cfg[best]
    cfg['no_sky']=(None,1.,1.)
    return dict(weights=cfg,metric=errors,primary=best)

def sphere(ll,xy):
    a,b=np.deg2rad(ll)
    r=np.linalg.norm(xy)/1737400
    u=np.arctan2(*xy)
    lat=np.arcsin(np.sin(a)*np.cos(r)+np.cos(a)*np.sin(r)*np.cos(u))
    lon=b+np.arctan2(np.sin(u)*np.sin(r)*np.cos(a),np.cos(r)-np.sin(a)*np.sin(lat))
    return np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])

def evaluate(cfg):
    results=[];metric=[];summary=[]
    for m in test+missions:
        P,g,y,d=data=load(m)
        if m in test:
            gt=truth(m)
            loc=np.load('../probabilistic_dem/sites.npz')['blocks'][m,:,2:4]
        for key,(_,w,t) in cfg['weights'].items():
            mode=cfg['primary'] if key=='no_sky' else key.removesuffix('_same')
            if key=='shuffle_same' and cfg['primary']=='weak':mode='weakshuffle'
            z,v=score(data,mode,w,t)
            if key=='no_sky':
                v=d[mode]
                x=np.logaddexp.reduce(v,2)
                x[P[...,0].max((1,2))<=0]=0
                z=logp(pool(x,g))
            choice=z.argmax(1)
            assert np.all((z==z.max(1,keepdims=True)).sum(1)==1)
            base=mode if mode!='sky' else 'fixed'
            for j,s in enumerate(y):
                k=choice[j]
                xy=d[base+'_c'][j,k,[0,2]]
                results.append(dict(region=m,group=j,method=key,truth=s,pred=k,hit=int(k==s),
                    bits=-z[j,s]/np.log(2),confidence=np.exp(z[j].max()),
                    brier=((np.exp(z[j])-np.eye(len(z[j]))[s])**2).sum(),east=xy[0],north=xy[1]))
                if m in test:
                    offset=gt[j,0,5:7]
                    origin=sphere(loc[s],offset)
                    end=3474800*np.arcsin(np.linalg.norm(sphere(loc[k],xy)-origin)/2)
                    cp=d[base+'_c'][j,s,[0,2]]
                    ids=g[j]
                    best=v[ids,s].argmax(1)
                    pose=d[base+'_p'][ids,s,best]
                    err=abs((pose-gt[j,:,:3]+180)%360-180)
                    ok=P[ids,:,:,0].max((1,2))>0
                    metric.append(dict(region=m,group=j,method=key,center=np.linalg.norm(offset),
                        conditional=np.linalg.norm(cp-offset),end=end,
                        given_angles=np.linalg.norm(d['oracle_weak_c' if mode=='weak' else 'oracle_c'][j,s,[0,2]]-offset)
                        if mode in ['translated','weak'] else '',yaw=np.median(err[ok,0]) if ok.any() else ''))
    for regions in [test,[15],[16],[17],missions]:
        for k in cfg['weights']:
            sub=[r for r in results if r['region'] in regions and r['method']==k]
            summary.append(dict(regions='-'.join(map(str,regions)),method=k,hits=sum(r['hit'] for r in sub),
              **{field:np.mean([r[field] for r in sub]) for field in ['bits','confidence','brier']}))
    save('predictions',results)
    save('metric_errors',metric)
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
        evaluate(json.loads(Path('config.json').read_text()))
