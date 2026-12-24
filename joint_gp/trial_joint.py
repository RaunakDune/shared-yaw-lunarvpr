from calibrate import *
def verify():
    for path in ['freeze.sha256','../ground_gp/freeze.sha256','../structure/freeze.sha256']:
        for line in Path(path).read_text().splitlines():
            h,name=line.split('  ')
            f=Path(path).parent/name
            assert hashlib.sha256(f.read_bytes()).hexdigest()==h,name

def corrected_search(m,cloud):
    if m in real:
        inputs,archive=masked(m)
    else:
        with chdir('../adjustment'):inputs=opt.load(m)
        step=int(cloud['step'])
        _,query=synthetic(m,step)
    def rerun(model,z):
        j=model.s['j'];ids=inputs[0][j];N=len(ids)
        if m in real:obs=archive[f'arr_{j}']
        else:obs=simulate(m,j,query[j:j+1],step)[0]
        tr,_=base.split(obs,j)
        R,r=b.fit(N,tr,True,depth_sd=.02)
        np.testing.assert_allclose(r,model.s['radius'],atol=1e-6)
        C,_=base.components(N,tr)
        w=np.zeros((N,3));w[:model.f]=model.geometry(z)[2]
        R=R@b.exp(w).transpose(0,2,1)
        inputs[3]['corrected']=np.array([np.r_[ids[i],ids[i+1],C[i,i+1],0,(R[i]@R[i+1].T).ravel()]
                         for i in range(N-1) if C[i,i+1]>=4]).reshape(-1,13)
        raw,_,_=opt.solve_group(inputs,ids,{'corrected':[(4,10)]})
        return beta*opt.logits(raw['corrected_4_10'])/np.sqrt(N)
    return rerun
def run():
    verify()
    cfg=json.load(open('config.json'))
    old=np.load('../marginal/apollo.npz')
    rows=[];angles=[];depth=[];motion=[];scores={}
    for m in test+real:
        scenes_m=data(m)
        cloud=np.load(f'../structure/cloud{m}.npz')
        rerun=corrected_search(m,cloud)
        y=cloud['y'];decisions=[]
        for s in scenes_m:
            j=s['j'];U,A,B=maps(s,cloud)
            results={'pivot':U.max(1)}
            err={'flat':prediction(s,s['rho'])}
            for mode in ['fixed','rotation','translation','independent','joint']:
                hold=Problem(s,cfg,True,mode)
                err[mode]=hold.predict(hold.solve())
                model=Problem(s,cfg,False,mode)
                z=model.solve();V=model.posterior(z)
                gain=model.contrast(z,V,A)
                results[mode]=score(U,gain,1.)
                if mode=='joint':
                    results['calibrated']=score(U,gain,cfg['weight'])
                    results['reverse']=score(U,model.contrast(z,V,B),1.)
                    results['search']=rerun(model,z)
                    cond=np.linalg.inv(model.normal(z)[0][:model.n,:model.n])
                    results['conditional']=score(U,model.contrast(z,cond,A),1.)
                    d,C,w=model.geometry(z)
                    for i in range(model.f):
                        take=np.where(model.c==i)[0]
                        if not len(take):continue
                        k=take[0]
                        motion.append(dict(region=m,group=j,frame=i,angle_deg=np.rad2deg(np.linalg.norm(w[i])),
                            center_m=np.linalg.norm(C[k]-s['C'][k]),radius_change_m=z[-1]*model.rad))
                if m in test or mode=='joint':
                    for i,t in enumerate(s['track']):
                        depth.append(dict(region=m,group=j,track=t,mode=mode,truth=s['truth'][i] if m<8 else '',
                              flat=s['rho'][i],estimate=z[i],sd=np.sqrt(max(0,V[i,i]))))
            for i in np.where(s['n']>=3)[0]:
                angles.append(dict(region=m,group=j,track=s['track'][i],**{k:v[i] for k,v in err.items()}))
            decisions.append(results)
        Z={k:np.stack([r[k] for r in decisions]) for k in decisions[0]}
        if m in real:
            assert np.array_equal(y,old[f'{m}_truth'])
            ref=old[f'{m}_pivot']
            np.testing.assert_allclose(Z['pivot']-Z['pivot'][:,:1],ref-ref[:,:1],atol=1e-6)
            Z['bundle']=old[f'{m}_bundle']
            for k in ['calibrated','joint','search','reverse']:Z['bundle_'+k]=Z['bundle']+(Z[k]-Z['pivot'])
        for k,z in Z.items():
            assert np.isfinite(z).all()
            scores[f'{m}_{k}']=z
            pred,bits,confidence,brier=metrics(z,y)
            for j,t in enumerate(y):
                rows.append(dict(region=m,group=j,method=k,truth=t,pred=pred[j],hit=int(t==pred[j]),
                         bits=bits[j],confidence=confidence[j],brier=brier[j]))
        print(m,flush=True)
    save('predictions',rows);save('angles',angles);save('depth',depth);save('motion',motion)
    np.savez_compressed('scores.npz',**scores)
    summary=[]
    for k in Z:
        for ms in [test,[15],[16],[17],real]:
            a=[r for r in rows if r['region'] in ms and r['method']==k]
            if a:summary.append(dict(method=k,regions='-'.join(map(str,ms)),hits=sum(r['hit'] for r in a),
                **{t:np.mean([r[t] for r in a]) for t in ['bits','confidence','brier']}))
    save('summary',summary)
if __name__=='__main__':run()
