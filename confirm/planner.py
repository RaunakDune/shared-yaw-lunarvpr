"""Terrain forecast and sealed six-view policy. NumPy only."""
import sys,contextlib
from functools import lru_cache
sys.path.insert(0,'../visibility')
import policy as old
from policy import Path,np,json,soft,save,hashlib
cfg=json.load(open('../visibility/config.json'))
gain=cfg['mix']['gain']
fresh=['f8','f9','f10','f11']
regions=old.test+fresh
methods=['terrain','dark','opposite','reserve','free','space','active']
def load(name):
    m=int(name[1:])
    root=Path('../orientation' if name[0]=='t' else '../visibility' if name[0]=='p' else '.')
    with contextlib.chdir('.' if name[0]=='f' else '../visibility'):
        rows=old.data('p'+name[1:] if name[0]=='f' else name)
    d=np.load(root/f'feature{m}.npz')
    if m>=15:
        lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        ids=[]
        for i in np.unique(lab['pan']):
            g=np.flatnonzero(lab['pan']==i)
            ids.append(g[np.argsort(lab['frame'][g])])
    else:ids=np.arange(len(d['P'])).reshape(-1,12)
    P=d['P'];sun=d['sun']
    for row,g in zip(rows,ids):
        assert np.allclose(sun[g],sun[g[0]]) and np.array_equal(row[2],d['valid'][g])
        yield row,P[g,:,1].astype(float),tuple(sun[g[0]])
@lru_cache(1)
def atlas(name):
    return {k:v.astype('f') for k,v in np.load('map_'+name+'.npz').items()}
@lru_cache(64)
def field(name,az,el):
    a=atlas(name)
    i=int(np.rint(az/5))%72
    u,v=np.deg2rad([az,el])
    s=np.array([np.sin(u)*np.cos(v),np.cos(u)*np.cos(v),np.sin(v)])
    incidence=(a['n']@s).clip(0,1)
    visible=np.clip(.5+(el-a['limit'][...,i])/.532,0,1)
    L=incidence**.61*visible
    sky=a['top']
    def mean(x):
        # 49 degree horizontal field, periodically extended.
        t=np.cumsum(np.pad(x,((0,0),(25,24)),mode='wrap'),axis=1,dtype=float)
        return (t[:,49:]-t[:,:-49])/49
    level=mean(sky)
    relief=np.sqrt((mean(sky**2)-level**2).clip(0))
    edge=mean(abs(sky-np.roll(sky,2,1)))
    near=mean(np.log1p(a['dist'][:,:,0]))
    lit=mean(L[:,:,0]);bright=mean(L.mean(2))
    return np.stack([level,relief,edge,near,lit,bright,mean((L>.07).mean(2)),
                     mean(visible.mean(2)),mean(abs(L[:,:,0]-L[:,:,2]))],2)
def forecast(n,history,field,sim):
    ids=np.array([h[0] for h in history])
    left=np.setdiff1d(np.arange(n),ids)
    delta=abs(left[:,None]-ids)
    sep=np.minimum(delta,n-delta).min(1)/n
    valid=[h for h in history if h[1]]
    K=len(field)
    mu=field.mean(1)
    if not valid:
        return left,sep,np.broadcast_to(mu,(len(left),*mu.shape)),np.zeros((len(left),K))
    index=np.array([h[0] for h in valid])
    angle=np.stack([h[2] for h in valid])
    speed=np.linspace(17,30,8) if sim else np.linspace(.78,1.22,8)*360/n
    speed=np.deg2rad(np.r_[speed,-speed])
    r=np.exp(1j*(np.deg2rad(angle)[:,:,None]-index[:,None,None]*speed)).sum(0)
    mass=soft(10*abs(r))
    bearing=np.angle(r)+left[:,None,None]*speed
    confidence=(abs(r)/len(valid))**2
    bins=np.rint(np.rad2deg(bearing)).astype(int)%360
    pred=field[np.arange(K)[None,:,None],bins]
    w=mass*confidence
    pred=(pred*w[None,:,:,None]).sum(2)+(1-w.sum(1))[None,:,None]*mu
    gap=np.abs((bearing[...,None]-np.deg2rad(angle.T[:,None,:])+np.pi)%(2*np.pi)-np.pi).min(-1)
    isolated=(mass*(gap>=np.deg2rad(55))).sum(-1)
    return left,sep,pred,isolated
def learn():
    rng=np.random.default_rng(7821)
    inputs=[];labels=[]
    for name in old.train:
        for (x,q,v,y,_),yaw,sun in load(name):
            f=field(name,*sun)
            for count in range(2,6):
                chosen=[0,1]+rng.choice(np.arange(2,12),count-2,replace=False).tolist()
                left,_,pred,_=forecast(12,[(i,v[i],yaw[i]) for i in chosen],f,True)
                inputs.extend(pred[:,y])
                labels.extend(v[left].astype(float))
    X=np.array(inputs);Y=np.array(labels)
    mu=X.mean(0);scale=X.std(0).clip(1e-6)
    X=(X-mu)/scale
    out=dict(mu=mu.tolist(),scale=scale.tolist())
    for key,n in [('terrain',9),('dark',4)]:
        H=np.c_[np.ones(len(X)),X[:,:n].clip(-4,4)]
        w=np.zeros(n+1)
        for _ in range(500):
            w-=.15*(H.T@(old.gate(H,w)-Y)/len(Y)+.015*w)
        out[key]=w.tolist()
    return out
def predict(pred,c,mode):
    w=c['dark' if mode=='dark' else 'terrain']
    z=((pred-c['mu'])/c['scale']).clip(-4,4)
    return 1/(1+np.exp(-w[0]-z[:,:,:len(w)-1]@w[1:]))
def select(hist,n,p,f,sim,c,mode):
    left,sep,a,iso=forecast(n,hist,f,sim)
    vis=predict(a,c,mode)
    k=len(p)
    # Expected separation of two plausible station profiles.
    sig=a[:,:,:4 if mode=='dark' else 9]/np.array(c['scale'][:4 if mode=='dark' else 9])
    diff=((sig[:,:,None]-sig[:,None,:])**2).mean(-1)
    pair=p[:,None]*p[None,:]*(1-np.eye(k))
    score=((.15+1-np.exp(-diff/2))*pair[None]*vis[:,:,None]).sum((1,2))
    score*=1-np.exp(-sep/.12)
    if len(hist)==5:
        score*=.01+iso[:,p.argmax()]
    if mode in ('terrain','dark','opposite','reserve'):
        if mode=='reserve':score=sep.copy()
        if len(hist)<5:
            allowed=left<=max(4,n*.5)
        else:
            allowed=(left>=n*.67)&(left<=n*.92)
        if allowed.any():score[~allowed]=-1
    if mode in ('active','space'):
        idx=old.propose(n,[h[0] for h in hist],[h[3] for h in hist],p,cfg,mode)
    else:idx=int(left[score.argmax()])
    return idx,float(vis[left==idx][0]@p)
def trial(n,reader,f,sim,c,mode):
    hist=[];total=0.;cert=[];observed=[]
    for t in range(6):
        if t<2:i=t
        else:
            i,pr=select(hist,n,p,f,sim,c,mode)
            cert.append(pr)
        assert i not in [h[0] for h in hist]
        if t==5:
            lead=p.argmax();runner=p.argsort()[-2]
            prior=p.copy();before=total.copy()
        x,q,v,yaw=reader(i)
        z,feat=old.view((x,q,v),cfg,'mix')
        if t>=2:observed.append(float(v))
        hist.append((i,v,yaw,feat))
        total=total+z
        p=soft(gain*total/np.sqrt(t+1))
    angles=[h[2][lead] for h in hist[:-1] if h[1]]
    gap=min([abs((a-yaw[lead]+180)%360-180) for a in angles],default=0.) if v else 0.
    unique=lambda a:int(a.argmax()) if (a==a.max()).sum()==1 else -1
    return dict(order=' '.join(str(h[0]) for h in hist),valid=sum(h[1] for h in hist),
        prevalid=len(angles),leader=unique(before),first=prior.max(),final=unique(total),confidence=p.max(),
        witness=unique(z),usable=int(v),gap=gap,margin=z[lead]-z[runner],
        forecast_brier=np.mean((np.array(cert)-observed)**2),prob=p)
def runblock(name,c,modes):
    for i,((x,q,v,y,e),yaw,sun) in enumerate(load(name)):
        for mode in modes:
            f=field(name,sun[0]+(180 if mode=='opposite' else 0),sun[1])
            a=trial(len(x),lambda j:(x[j],q[j],v[j],yaw[j]),f,int(name[1:])<15,c,mode)
            p=a.pop('prob')
            yield dict(block=name,group=i,truth=y,elevation=round(e,4),method=mode,**a,
                       bits=-np.log2(p[y]),brier=((p-np.eye(len(p))[y])**2).sum())
def accepted(r,t,rule):
    ok=r['leader']>=0 and r['leader']==r['final'] and r['prevalid']>=2 and r['confidence']>=t
    if rule=='six':return True
    if rule=='threshold':return r['valid']>=2 and r['confidence']>=t and r['final']>=0
    if rule=='stable':return ok
    if rule=='vote':return ok and r['witness']==r['leader']
    return ok and r['witness']==r['leader'] and r['gap']>=55
def fit():
    c=learn()
    a=[r for name in old.cal for r in runblock(name,c,['terrain'])]
    grid=[]
    for t in [.5,.6,.7,.75,.8,.85,.9,.95,.99,1.01]:
        sel=[r for r in a if accepted(r,t,'confirm')]
        grid.append([t,len(sel),sum(r['truth']!=r['final'] for r in sel)])
    c['grid']=grid
    c['threshold']=min(t for t,n,e in grid if e<=.1*n)
    return c
if __name__=='__main__':
    c=fit()
    print(c['grid'])
    Path('config.json').write_bytes((json.dumps(c,indent=2)+'\n').encode())
