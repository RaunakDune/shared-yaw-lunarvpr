"""Secondary diagnostic. Hold out interior scores conditional on full-panorama poses."""
from position import *
def shared(m):
    if m<12:
        src=np.load('../neighborhoods/'+names[m]+'.npz')
        a=np.load(f'../neighborhoods/block{m}.npz')
        rng=np.random.default_rng(56294+m)
        rng.uniform(0,2*np.pi)
        rng.uniform(-15,15,(24,2))
        step=int(a['step'])
        z=noise(rng,src['z'],step)
        for _ in range(3):rng.standard_normal(z.shape)
        head=rng.uniform(0,360,24)
        model=Map(z,step)
        for j,loc in enumerate(a['xy']):
            camera=a['approx'].copy()
            camera[:,:,0]+=(a['heading'][:,j]-head)[:,None]
            yield model,loc,rays(camera,32),T(a['im']),T(a['mask'])
    else:
        cam=np.load(f'../inverse/cam{m}.npz')
        ids=cam['ids']
        im,mask=images(m,ids)
        tiles=np.load(f'../discriminate/local{m}.npz')
        y,x=t.meshgrid(*[T(np.arange(32)*16+7.5-255.5)]*2,indexing='ij')
        f=T(cam['f'][ids])[:,:,None,None].expand_as(im)
        raw=t.stack([x.expand_as(f),-y.expand_as(f),f],-1)
        for j,z in enumerate(tiles['z']):
            ray=(raw.flatten(2,3)@T(cam['Q'][:,:,j])).reshape(raw.shape)
            loc=np.repeat(cam['offset'][:,j],4,0)
            yield Map(z,int(tiles['step'])),loc,ray,im,mask
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        data=np.stack([run_fold(*v) for v in shared(m)],1)
        np.savez_compressed(out/f'cond{m}.npz',records=data,folds=folds)
        print('conditional',m,flush=True)
