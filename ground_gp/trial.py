"""Frozen score computation, separate predictive and geographic tasks."""
from posterior import *
def verify():
    for path in ['freeze.sha256','../structure/freeze.sha256']:
        for line in Path(path).read_text().splitlines():
            h,name=line.split('  ')
            f=Path(path).parent/name
            assert hashlib.sha256(f.read_bytes()).hexdigest()==h,name

def run():
    cfg=json.load(open('config.json'))
    w=cfg['weight']
    old=np.load('../marginal/apollo.npz')
    rows=[];depth=[];angles=[];scores={}
    for m in test+real:
        cache=np.load(f'../structure/cloud{m}.npz')
        y=cache['y']
        decisions=[]
        for s in scenes(m):
            j=s['j']
            tri=cache[f'x{j}'][s['track'],9]
            errors={'rotation':prediction(s,np.zeros_like(s['rho'])),
                    'flat':prediction(s,s['rho']),'tri':tri}
            for k in ['full','independent','fixed','capped']:
                q,physical,sd,*_=solve(s,cfg,k)
                errors[k]=prediction(s,q)
                if k=='full':
                    _,rho,unc,*_=solve(s,cfg,k,False)
                    for i,t in enumerate(s['track']):
                        depth.append(dict(region=m,group=j,track=t,views=s['n'][i],flat=s['rho'][i],
                                  estimate=rho[i],sd=unc[i],truth=s['truth'][i] if m<8 else ''))
            for i in np.where(s['n']>=3)[0]:
                angles.append(dict(region=m,group=j,track=s['track'][i],**{k:v[i] for k,v in errors.items()}))
            U,A=geographic(s,cache,cfg)
            z={'pivot':U.max(1)}
            for k,v in A.items():z[k]=score(U,v,w)
            decisions.append(z)
        Z={k:np.stack([r[k] for r in decisions]) for k in decisions[0]}
        if m in real:
            assert np.array_equal(y,old[f'{m}_truth'])
            ref=old[f'{m}_pivot']
            np.testing.assert_allclose(Z['pivot']-Z['pivot'][:,:1],ref-ref[:,:1],atol=1e-6)
            Z['bundle']=old[f'{m}_bundle']
            for k in ['full','reverse','capped']:Z['bundle_'+k]=Z['bundle']+(Z[k]-Z['pivot'])
        for k,z in Z.items():
            assert np.isfinite(z).all()
            scores[f'{m}_{k}']=z
            pred,bits,confidence,brier=metrics(z,y)
            for j,t in enumerate(y):
                rows.append(dict(region=m,group=j,method=k,truth=t,pred=pred[j],hit=int(t==pred[j]),
                         bits=bits[j],confidence=confidence[j],brier=brier[j]))
        print(m,flush=True)
    save('predictions',rows);save('angles',angles);save('inverse_depth',depth)
    np.savez_compressed('scores.npz',**scores)
    summary=[]
    for k in Z:
        for ms in [test,[15],[16],[17],real]:
            a=[r for r in rows if r['region'] in ms and r['method']==k]
            if a:summary.append(dict(method=k,regions='-'.join(map(str,ms)),hits=sum(r['hit'] for r in a),
                **{t:np.mean([r[t] for r in a]) for t in ['bits','confidence','brier']}))
    save('summary',summary)
if __name__=='__main__':
    verify()
    if sys.argv[1:]==['build']:
        for m in test+real:prepare(m)
    run()
