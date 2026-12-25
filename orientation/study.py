"""NumPy replay. Run fit on development regions only before locking the model."""
from pathlib import Path
import hashlib,csv,json,sys,numpy as np
sys.path.insert(0,'../contrast')
from compare import pool,save,logp
dev=[0,2,4]
polar=[8,9,10,11]
apollo=[15,16,17]
ordinary=[1,3,5]
arms=dict(joint=[0,1],axis=[0],signed=[1])
controls=dict(opposite=[0,2],quarter=[0,3],plus=[0,4],minus=[0,5],shift=[7,6])
def read(f):
    with open(f+'.csv') as stream:return list(csv.DictReader(stream))
def load(m):
    d=dict(np.load(f'feature{m}.npz'))
    P,X,v=d['P'],d['X'],d['valid']
    assert not X[~v].any() and np.isfinite(X).all()
    if m not in polar:
        r=np.load(f'../semantic/scene{m}.npz')
        ix=list(range(4)) if m in dev else [m//2 if m<8 else 0]
        assert r['pixels']==d['pixels']
        np.testing.assert_array_equal(P,r['pose'][ix].reshape(P.shape))
        np.testing.assert_array_equal(v,r['vis'][ix].reshape(-1)>=.1)
    if m in apollo:
        lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        groups=[np.flatnonzero(lab['pan']==p) for p in np.unique(lab['pan'])]
        y=np.load(f'../inverse/prior{m}.npz')['y']
        sc=[a for a in read('solar') if int(a['mission'])==m]
        times=[a for a in read('times') if int(a['mission'])==m]
        assert len(y)==len(groups)==len(sc)==len(times)
        for i,g in enumerate(groups):
            assert min(lab['frame'][g])==times[i]['first'] and times[i]['get']==sc[i]['get']
            assert np.allclose(d['sun'][g],np.array([sc[i]['az'],sc[i]['el']],float))
    else:
        groups=np.arange(len(P)).reshape(-1,12);y=np.arange(len(groups))%12
        if m in polar:
            assert np.allclose(d['sun'][:,1],np.repeat([1,3,5],144))
            assert np.allclose(d['sun'],np.repeat(d['sun'][::144],144,0))
    return pool(P[...,0].astype(float)*v[:,None],groups),pool(X.astype(float),groups),y,np.array([v[g].sum() for g in groups])
def bits(z,y):return -logp(z)[np.arange(len(y)),y]/np.log(2)
def project(x,ids,w):return x[:,:,ids,:].reshape(*x.shape[:2],-1)@np.asarray(w)
def fit():
    _,X,y,_=map(np.concatenate,zip(load(0),load(2)))
    sky,t,Y,_=load(4)
    grid=[0.,.0625,.125,.25,.5,1.,2.,4.,8.]
    def select(x,base):
        losses=[float(bits(base+w*x,Y).mean()) for w in grid]
        return grid[np.argmin(losses)],losses
    b,curve=select(sky,0)
    cfg=dict(sky=b,sky_loss=curve,grid=grid)
    for k,ids in arms.items():
        A=X[:,:,ids].reshape(*X.shape[:2],-1)
        A-=A.mean(1,keepdims=True)
        scale=A.std((0,1)).clip(1e-6)
        A/=scale
        w=np.zeros(len(scale))
        for _ in range(800):
            r=np.exp(logp(A@w))
            r[np.arange(len(y)),y]-=1
            w=np.maximum(0,w-.04*(np.einsum('ij,ijk->k',r,A)/len(y)+.15*w))
        weights=(w/scale).tolist()
        z=project(t,ids,weights)
        gain,loss=select(z,b*sky)
        solo,cost=select(z,0)
        cfg[k]=dict(weights=weights,gain=gain,solo=solo,loss=loss,cost=cost)
    return cfg
def run():
    for l in Path('freeze.sha256').read_text().splitlines():
        digest,f=l.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
    cfg=json.load(open('config.json'))
    archive=np.load('../marginal/apollo.npz')
    rows=[];scores={}
    for m in ordinary+polar+apollo:
        sky,t,y,n=load(m)
        z={'sky':cfg['sky']*sky}
        for k,ids in {**arms,**controls}.items():
            a=cfg[k if k in arms else 'joint']
            h=project(t,ids,a['weights'])
            z[k]=z['sky']+a['gain']*h
            z[k+'_alone']=a['solo']*h
        if m in apollo:
            np.testing.assert_array_equal(y,archive[f'{m}_truth'])
            z['bundle']=archive[f'{m}_bundle']
            for k in ['joint','axis','signed','opposite','shift']:
                z['bundle_'+k]=z['bundle']+(z[k]-z['sky'])
        for k,h in z.items():
            scores[f'{m}_{k}']=h
            p=np.exp(logp(h));loss=bits(h,y)
            for i,a in enumerate(y):
                pred=h[i].argmax() if (h[i]==h[i].max()).sum()==1 else -1
                rows.append(dict(region=m,group=i,station=a,valid=n[i],method=k,pred=pred,hit=int(pred==a),
                  bits=loss[i],confidence=p[i].max(),brier=np.sum((p[i]-np.eye(p.shape[1])[a])**2)))
    save('predictions',rows)
    np.savez_compressed('scores.npz',**scores)
    sets=dict(sim=ordinary,north=polar[:2],south=polar[2:],polar=polar,A15=[15],A16=[16],A17=[17],Apollo=apollo)
    summary=[];paired=[]
    for name,ms in sets.items():
        for elev in ([0,1,3,5] if ms[0] in polar else [0]):
            def arm(k):
                return [x for x in rows if x['method']==k and x['region'] in ms and
                        (elev==0 or x['group']//12==(elev-1)//2)]
            for k in z:
                a=arm(k)
                if a:summary.append(dict(sample=name,elevation=elev,method=k,n=len(a),hits=sum(x['hit'] for x in a),
                    ties=sum(x['pred']==-1 for x in a),valid=sum(x['valid'] for x in a),
                    **{v:np.mean([x[v] for x in a]) for v in ['bits','confidence','brier']}))
    save('summary',summary)
    rng=np.random.default_rng(561)
    for name in ['Apollo','polar','sim']:
        for k,b in [('joint',r) for r in ['sky','signed','axis','opposite','quarter','shift','plus','minus']]+[('bundle_joint','bundle'),('signed','opposite'),('joint_alone','opposite_alone')]:
            if name!='Apollo' and k.startswith('bundle'):continue
            boot=np.zeros((20000,3));delta=[]
            for m in sets[name]:
                def arm(r):return [x for x in rows if x['region']==m and x['method']==r]
                a,c=arm(k),arm(b)
                ids=np.array([x['station'] for x in a])
                d=np.array([[x['hit']-y['hit'],x['bits']-y['bits'],1] for x,y in zip(a,c)])
                delta.extend(d[:,0])
                u=np.stack([d[ids==j].sum(0) for j in np.unique(ids)])
                boot+=u[rng.integers(len(u),size=(len(boot),len(u)))].sum(1)
            lo,hi=np.percentile(boot[:,:2]/boot[:,2:],[2.5,97.5],axis=0)
            paired.append(dict(sample=name,method=k,reference=b,wins=delta.count(1),losses=delta.count(-1),
                    lo=lo[0],hi=hi[0],bits_lo=lo[1],bits_hi=hi[1]))
    save('paired',paired)
if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        Path('config.json').write_bytes((json.dumps(fit(),indent=2)+'\n').encode())
    else:run()
