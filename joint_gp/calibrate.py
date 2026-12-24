from bundle_gp import *

def maps(s,cloud):
    j=s['j'];r=s['radius']
    Q=cloud[f'q{j}'];v=cloud[f'v{j}']
    U=beta*(v.reshape(-1,5)+opt.prior)/np.sqrt(len(Q))
    grid=cloud['grid'];step=int(cloud['step'])
    first=s['obs'][s['a']]
    idx=first[:,0].astype(int)
    D=np.einsum('ni,nkij->knj',first[:,2:5],Q[idx])
    C=r*b.unit(Q[idx,:,2].transpose(1,0,2)*[1,0,1])
    rho=np.maximum(-D[:,:,1]/1.6,0)
    P=C+D/rho.clip(.01)[:,:,None]
    g=np.repeat(grid,5,0)
    a,h=np.tile(offset,(len(grid),1)).T[:,:,None]
    H=sample(g,step,a,h)
    def mean(sign):
        dif=sample(g,step,a+sign*P[...,0],h+sign*P[...,2])-H
        return np.nan_to_num(dif).clip(-1.6,1.6)*rho/1.6*(rho>=.01)
    return U,mean(1),mean(-1)
def validate(s,cfg):
    rng=np.random.default_rng(3769)
    model=Problem(s,cfg,False)
    z=model.mu+rng.normal(size=model.size)*.03
    _,J=model.linear(z)
    err=[]
    for _ in range(10):
        u=rng.normal(size=model.size)
        approx=(model.linear(z+1e-6*u,False)-model.linear(z-1e-6*u,False)).ravel()/2e-6
        err.append(np.max(abs(approx-J@u)))
    print('max directional error',max(err),flush=True)
    assert max(err)<1e-7
    z=model.solve()
    H,_=model.normal(z)
    n=model.n
    schur=H[:n,:n]-H[:n,n:]@np.linalg.solve(H[n:,n:],H[n:,:n])
    np.testing.assert_allclose(np.linalg.inv(schur),model.posterior(z),rtol=1e-6,atol=1e-8)
def fit():
    trained=[s for m in train for s in data(m)]
    cfg=dict(prior=train_prior(trained),motion=motion_prior(),sigma=.004,strength=1.)
    validate(trained[1],cfg)
    sets=[s for m in cal for s in data(m)]
    losses=[]
    for strength in [.1,.25,.5,1.]:
        for sigma in [.001,.002,.004,.008,.016]:
            cfg.update(strength=strength,sigma=sigma)
            vals=[]
            for s in sets:
                problem=Problem(s,cfg,True)
                errs=problem.predict(problem.solve())[s['n']>=3]
                vals.extend(np.log1p((errs/.01)**2))
            losses.append([float(np.mean(vals)),strength,sigma])
    _,strength,sigma=min(losses)
    cfg.update(strength=strength,sigma=sigma,losses=losses)
    grid=[]
    samples=[];ratio=[]
    for s in sets:
        cloud=np.load(f"../structure/cloud{s['m']}.npz")
        model=Problem(s,cfg,False)
        z=model.solve();V=model.posterior(z)
        ratio.extend(abs(z[:model.n]-s['truth'])/np.sqrt(V.diagonal()))
        U,A,_=maps(s,cloud)
        samples.append((U,model.contrast(z,V,A),cloud['y'][s['j']]))
    cfg['interval']=float(np.quantile(ratio,.95))
    for w in [0,.001,.005,.025,.125,.5,2,8,32]:
        logits=np.stack([score(U,A,w) for U,A,y in samples])
        y=np.array([y for U,A,y in samples])
        grid.append([float(metrics(logits,y)[1].mean()),w])
    cfg.update(weight=min(grid)[1],positive=min(grid[1:])[1],grid=grid)
    return cfg
if __name__=='__main__':
    cfg=fit();print(cfg)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
