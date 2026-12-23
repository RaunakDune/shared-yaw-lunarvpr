"""Post-hoc synthetic diagnostic with ground-truth attitude and displaced cameras."""
from sample_grid import *
@t.no_grad()
def sweep(m):
    tr.setup(m)
    truths=np.load(f'pset{m}.npz')['truth']
    ids=np.load(f'../inverse/cam{m}.npz')['ids']
    im,mask=images(m,ids)
    y,x=t.meshgrid(*[T(np.arange(N)*16+7.5-255.5)]*2,indexing='ij')
    raw=t.stack([x,-y,t.full_like(x,tr.F)],-1)
    grid=[100,300,600,1200,3000]
    records=[];offsets=[]
    for j in range(12):
        truth=truths[j]
        Q=T(np.stack([tr.rotation(*truth[i%12,:3]).T for i in ids[j]]))
        ray=(raw.reshape(1,-1,3)@Q).reshape(1,8,N,N,3)
        az=np.random.default_rng(55701+100*m+j).uniform(0,np.pi/2)+np.arange(4)*np.pi/2
        direction=np.stack([np.sin(az),np.cos(az)],1)
        delta=np.concatenate([np.zeros((1,2))]+[r*direction for r in grid])
        offset=truth[0,5:7]+delta
        z,step,_=tr.grid(j)
        model=Terrain(z,step,offset)
        n=len(offset)
        a=score(model,ray.expand(n,-1,-1,-1,-1),im[j:j+1].expand(n,-1,-1,-1),
                mask[j:j+1].expand(n,-1,-1,-1),False)
        assert t.isfinite(a).all()
        records.append(a.cpu().numpy());offsets.append(offset)
        del model
        print(m,j,flush=True)
    np.savez_compressed(out/f'spacing{m}.npz',S=np.stack(records),offset=offsets,grid=grid)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):sweep(m)
