"""Simulation calibration and frozen panorama scoring."""
import sys,contextlib
sys.path.insert(0,'../contrast')
from compare import inputs,save,np,Path,json,hashlib,logp,pool,test,missions
cal=[4,6]
methods=['full','aligned','balanced','unordered','axial','fine','uniform','coarse','signed','mirror','average','independent']
def load(m):
    d=dict(np.load(f'costs{m}.npz'))
    ref=np.load(f'../semantic/scene{m}.npz')
    ix=list(range(4)) if m in cal else [m//2 if m<8 else 0]
    assert ref['pixels']==d['pixels']
    np.testing.assert_array_equal(ref['pose'][ix].reshape(d['P'].shape),d['P'])
    np.testing.assert_array_equal(ref['vis'][ix].reshape(-1)>=.1,d['valid'])
    if m in cal:
        g=np.arange(576).reshape(48,12);y=np.arange(48)%12
    else:
        with contextlib.chdir('../contrast'):P,_,g,y=inputs(m)
        np.testing.assert_allclose(P[:,:,0],d['P'],atol=.001)
    sun=ref['sun'][:,ix].transpose(1,0,2).reshape(-1,2) if m<8 else None
    sky=pool(d['P'][...,0].astype(float)*d['valid'][:,None],g)
    return d,g,y,sky,sun
def evidence(data,k,w):
    d,g,y,sky,sun=data
    a=d['full' if k in ['average','independent'] else k].astype(float)
    if k=='independent':
        return pool(np.logaddexp.reduce(w*a,2)-np.log(16),g)
    x=pool(a,g)
    if k=='average':return w*x.mean(2)
    return np.logaddexp.reduce(w*x,2)-np.log(16)

def cost(z,y):return -logp(z)[np.arange(len(y)),y].mean()/np.log(2)
def fit():
    sets=[load(m) for m in cal]
    def meanloss(xs):return float(np.mean([cost(x,d[2]) for x,d in zip(xs,sets)]))
    grid=[[meanloss([v*d[3] for d in sets]),v] for v in [.25,.5,1.,2.]]
    b=min(grid)[1]
    config=dict(sky=b,skygrid=grid)
    for k in methods:
        pairs=[]
        for w in [0.,.5,1.,2.,4.,8.,16.,32.,64.,128.,256.]:
            x=[evidence(d,k,w) for d in sets]
            pairs.append([w,meanloss(x),meanloss([v+b*d[3] for d,v in zip(sets,x)])])
        config[k]=dict(grid=pairs,solo=min(pairs,key=lambda a:a[1])[0],
            fused=min(pairs,key=lambda a:a[2])[0],positive=min(pairs[1:],key=lambda a:a[2])[0])
    return config

def verify():
    for row in Path('freeze.sha256').read_text().splitlines():
        h,f=row.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
def run():
    verify()
    cfg=json.load(open('config.json'))
    records=[];light=[];scores={}
    archive=np.load('../marginal/apollo.npz')
    for m in test+missions:
        data=load(m);d,g,y,sky,sun=data
        base=sky*cfg['sky']
        Z={'sky':base}
        for k in methods:
            Z[k+'_only']=evidence(data,k,cfg[k]['solo'])
            Z[k]=base+evidence(data,k,cfg[k]['fused'])
            Z[k+'_common']=base+evidence(data,k,cfg['full']['positive'])
            if m in test and k in d:
                h=pool(d[k].astype(float),g)[np.arange(len(y)),y]
                t=h.argmax(1)
                for i,(az,el) in enumerate(sun):
                    if np.ptp(h[i])<1e-9:continue
                    de=abs((45*(t[i]%8)-az+180)%360-180)
                    light.append(dict(region=m,group=i,method=k,azimuth=az,elevation=el,error=de,
                        bin_hit=int(de<=22.5),elev_hit=int((el==28)==(t[i]>=8))))
        if m in missions:
            assert np.array_equal(y,archive[f'{m}_truth'])
            Z['bundle']=archive[f'{m}_bundle']
            for k in ['full','mirror']:
                Z['bundle_'+k]=Z['bundle']+Z[k+'_common']-base
        for k,z in Z.items():
            scores[f'{m}_{k}']=z
            lp=logp(z)
            pred=lp.argmax(1)
            pred[(lp==lp.max(1,keepdims=True)).sum(1)>1]=-1
            for i,t in enumerate(y):
                records.append(dict(region=m,group=i,method=k,truth=t,pred=pred[i],hit=int(pred[i]==t),
                   bits=-lp[i,t]/np.log(2),confidence=np.exp(lp[i]).max(),brier=((np.exp(lp[i])-np.eye(len(lp[i]))[t])**2).sum()))
    save('predictions',records);save('solar',light);np.savez_compressed('scores.npz',**scores)
    summary=[]
    for k in Z:
        for ms in [test,[15],[16],[17],missions]:
            rows=[r for r in records if r['region'] in ms and r['method']==k]
            if rows:summary.append(dict(method=k,regions='-'.join(map(str,ms)),hits=sum(r['hit'] for r in rows),
                ties=sum(r['pred']==-1 for r in rows),**{v:np.mean([r[v] for r in rows]) for v in ['bits','confidence','brier']}))
    save('summary',summary)
if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        cfg=fit()
        print(cfg['skygrid'])
        for k in methods:print(k,cfg[k]['solo'],cfg[k]['fused'],np.round(np.min(cfg[k]['grid'],axis=0),4))
        Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
    else:run()
