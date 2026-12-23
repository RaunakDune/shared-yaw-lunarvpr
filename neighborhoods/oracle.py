"""Exploratory known-pose diagnostics on the six simulation test blocks."""
from generate import *
@t.no_grad()
def diagnose(m):
    assert m in test
    b=np.load(out/f'block{m}.npz')
    rng=np.random.default_rng(56294+m)
    rng.uniform(0,2*np.pi)
    delta=rng.uniform(-15,15,(24,2))
    xy=b['xy']
    np.testing.assert_allclose(b['pos'],xy[b['y']]+delta)
    step=int(b['step'])
    src=np.load(out/(names[m]+'.npz'))
    assert hashlib.sha256(src['z'].tobytes()).hexdigest()==str(b['digest'])
    z=noise(rng,src['z'],step)
    np.testing.assert_allclose(horizon(z,step,xy),b['map_sky'],atol=.00001)
    # Match the original floating-point intensities rather than saved 8-bit previews.
    query=noise(rng,src['z'],step)
    head=rng.uniform(0,360,24)
    rng.uniform(0,360,24);rng.uniform(6,14,12);rng.uniform(20,34,12)
    angles=rng.uniform([-2,-23,-12],[2,-4,12],(24,8,3))
    np.testing.assert_allclose(head+15+angles[:,0,0],b['pose'][:,0,0])
    ray=rays(b['pose'],32)
    im,mask=photos(query,step,b['pos'],b['pose'],b['sun'],rng)
    np.testing.assert_array_equal(mask.cpu().numpy(),b['mask'])
    np.testing.assert_allclose(im.cpu().numpy(),b['im'],atol=1.01)
    variants=[]
    for arm,offsets in enumerate([np.zeros_like(delta),delta,delta]):
        scores=[]
        for j,station in enumerate(xy):
            if arm==2:
                pose=b['approx'].copy()
                pose[:,:,0]+=(b['heading'][:,j]-head)[:,None]
                ray=rays(pose,32)
            model=Terrain(z,step,station+offsets)
            scores.append(score(model,ray,im,mask,True).cpu().numpy())
        variants.append(np.stack(scores,1))
    np.savez_compressed(out/f'factorial{m}.npz',S=np.stack(variants))
    print('done',m,flush=True)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):diagnose(m)
