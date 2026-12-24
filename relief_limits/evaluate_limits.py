from baseline import *
def verify():
    for path in ['freeze.sha256','../joint_gp/freeze.sha256','../ground_gp/freeze.sha256','../structure/freeze.sha256']:
        for line in Path(path).read_text().splitlines():
            h,name=line.split('  ')
            assert hashlib.sha256((Path(path).parent/name).read_bytes()).hexdigest()==h,name

def run():
    verify()
    cfg=json.load(open('config.json'))
    records=[];lamrows=[];pred=[];scale=[];checks=[]
    archive=np.load('../marginal/apollo.npz')
    for m in test+real:
        scenes_m=data(m)
        cloud=np.load(f'../structure/cloud{m}.npz')
        step=int(cloud['step']);truth=cloud['y']
        decisions=[]
        for s in scenes_m:
            j=s['j']
            args=design(s,cfg)
            if args is None:
                U=beta*(cloud[f'v{j}'].reshape(-1,5)+opt.prior)/np.sqrt(len(cloud[f'q{j}']))
                z={'pivot':U.max(1)}
                for mode in ['known','free','prior']:
                    z[mode+'_only']=np.zeros(len(U))
                    z[mode]=z['pivot']
                z.update(reverse=z['pivot'],calibrated=z['pivot'],reflected_only=np.zeros(len(U)))
                decisions.append(z)
                continue
            A,B,y,xy,part,sel,span=args
            U,H,R=templates(s,cloud,sel)
            n=len(sel);t=truth[j]
            z={'pivot':U.max(1)}
            F=eliminate(A,B,y)
            static=design(s,cfg,True)[0]
            null=np.linalg.norm(F['free'][0]@np.c_[xy,np.ones(n)])/max(1,np.linalg.norm(F['known'][0]))
            checks.append(dict(region=m,group=j,zero=np.linalg.norm(static),plane=null))
            assert null<1e-6 and np.linalg.norm(static)<1e-7
            for mode,(I,g) in F.items():
                lam=spectrum(I,xy,part,step)
                lamrows.extend(dict(region=m,group=j,camera=mode,mode=k,eigenvalue=v) for k,v in enumerate(lam))
                M,upper,binary=geographic(I,g,H)
                V=geographic(I,g,R)[0]
                z[mode+'_only']=M[:,0]
                z[mode]=score(U,M/n,1.)
                if mode=='prior':
                    z['calibrated']=score(U,M/n,cfg['weight'])
                    z['reverse']=score(U,V/n,1.)
                    z['reflected_only']=V[:,0]
                records.append(dict(region=m,group=j,camera=mode,step=step,tracks=n,
                    median_range=np.median(1/s['rho'][sel]),median_span=np.median(span),zero_span=sum(span<1e-8),
                    modes25=int(sum(lam>=16)),modes50=int(sum(lam>=4)),modes100=int(sum(lam>=1)),
                    bits25=.5*np.log2(1+lam/16).sum(),upper=upper,entropy=np.log2(len(U)),nearest=binary,
                    true_score=M[t,0]/n,reflected=V[t,0]/n))
                # Equal-amplitude (0.25 m peak) plane waves, averaged over phase and direction.
                for wavelength in [4,8,16,32,64,128]:
                    theta=np.arange(12)*np.pi/12
                    phase=xy@np.stack([np.sin(theta),np.cos(theta)])*(2*np.pi/wavelength)
                    P=.25*np.c_[np.cos(phase),np.sin(phase)]
                    response=np.sum(P*(I@P))/P.shape[1]
                    scale.append(dict(region=m,group=j,camera=mode,wavelength=wavelength,
                           resolved=int(wavelength>=2*step),snr2=max(0,response)))
            decisions.append(z)
        for k in decisions[0]:
            Z=np.stack([a[k] for a in decisions])
            if m in real and k=='pivot':
                ref=archive[f'{m}_pivot']
                np.testing.assert_allclose(Z-Z[:,:1],ref-ref[:,:1],atol=1e-6)
                assert np.array_equal(archive[f'{m}_truth'],truth)
            ix,bits,conf,br=metrics(Z,truth)
            ix[(abs(Z-Z.max(1,keepdims=True))<1e-9).sum(1)>1]=-1
            for j,t in enumerate(truth):
                pred.append(dict(region=m,group=j,method=k,truth=t,pred=ix[j],hit=int(ix[j]==t),
                                 bits=bits[j],confidence=conf[j],brier=br[j]))
        print(m,flush=True)
    save('panoramas',records);save('spectrum',lamrows);save('wavelength',scale)
    save('decisions',pred);save('nulls',checks)
    sweep(cfg)
if __name__=='__main__':run()
