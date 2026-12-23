"""Three-way position fits. Run from dense/ with one visible GPU per process."""
import sys,time
from pathlib import Path
sys.path.insert(0,'../crossview')
from position import np,t,T,sim,apollo,optimize,objective,beta
out=Path('../threeway')
# Two contiguous triples on opposite sides of the held-out frames.
split=(np.arange(4)[:,None]+np.array([1,2,3,5,6,7,0,4]))%8
assert np.all(np.sort(split)==np.arange(8))
assert sorted(split[:,6:].ravel())==list(range(8))

class Record:
    """Retain the first 25 position scores from the unchanged grid initializer."""
    def __init__(self,model,origin):
        self.model=model
        self.origin=origin
        self.grid=[]
    def align(self,x,*args):
        a=self.model.align(x,*args)
        if len(self.grid)<25:
            d=x-self.origin
            self.grid.append(t.cat([d,objective(a,d)[:,None]],1))
        return a

def estimate(model,loc,ray,im,mask,check=False):
    b=len(ray)
    origin=T(np.broadcast_to(loc,(b*4,2)).copy())
    twin=origin.repeat_interleave(2,0)
    def gather(a):
        return a[:,split[:,:6].reshape(8,3)].flatten(0,1)
    rec=Record(model,twin)
    fits=list(map(gather,(ray,im,mask)))
    result=optimize(rec,twin,*fits)
    grid=t.stack(rec.grid,1)
    assert grid.shape==(8*b,25,3)
    xy,energy=grid[:,:,:2],grid[:,:,2]
    assert t.allclose(energy.max(1).values,objective(result[1][1],result[1][0]),atol=2e-6)
    prob=(beta*energy).softmax(1)
    avg=(prob[:,:,None]*xy).sum(1)
    var=(prob*(xy-avg[:,None]).square().sum(-1)).sum(1)
    # A 2 m standard deviation floor per coordinate limits single-fit influence.
    precision=(var+8).reciprocal().view(-1,2)
    weights=precision/precision.sum(1,keepdim=True)
    pos=result[-1][0].view(-1,2,2)
    fused=(pos*weights[:,:,None]).sum(1)
    if check:return pos,var,fused
    # Re-evaluate the fit views at the fused position, without changing it.
    fit_sun=model.align(twin+fused.repeat_interleave(2,0),*fits)
    # Only here are the third views passed to the renderer.
    hold=[v[:,split[:,6:]].flatten(0,1) for v in (ray,im,mask)]
    records=[]
    for delta,a in [(t.zeros_like(fused),result[0][1]),(fused,fit_sun)]:
        B=model.align(origin+delta,*hold)
        records.append(t.cat([a.view(-1,2,16).mean(1),B],1))
    h=t.cat([pos.reshape(-1,4),var.view(-1,2),fused,*records],1)
    assert t.isfinite(h).all()
    return h.reshape(b,4,-1).cpu().numpy()

def run(m):
    records=[]
    for j,args in enumerate(sim(m) if m<12 else apollo(m)):
        if j==0 and m==0:
            model,loc,ray,im,mask=args
            first=estimate(model,loc,ray[:1],im[:1],mask[:1],True)
            pert=im[:1].clone()
            pert[:,[0,4]]=255-pert[:,[0,4]]
            second=estimate(model,loc,ray[:1],pert,mask[:1],True)
            for a,b in zip(first,second):
                t.testing.assert_close(a.reshape(4,-1)[0],b.reshape(4,-1)[0])
            assert not t.allclose(first[-1][1:],second[-1][1:])
            print('held-out perturbation passed',flush=True)
        records.append(estimate(*args))
    np.savez_compressed(out/f'run{m}.npz',data=np.stack(records,1),split=split)
    print('done',m,flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):run(m)
