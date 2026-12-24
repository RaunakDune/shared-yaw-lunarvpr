"""Reconstruct reserved tracks from the same archived masked features."""
import sys
sys.path.insert(0,'../structure')
from relief import *
def prepare(m):
    dest=Path(f'../structure/cloud{m}.npz')
    if not dest.exists():
        with chdir('../structure'):build(m)
    cache=np.load(dest)
    if m<8:
        _,query=synthetic(m,int(cache['step']))
    else:
        data,archive=masked(m)
    out={}
    for j in range(len(cache['y'])):
        if m<8:
            obs=simulate(m,j,query[j:j+1],int(cache['step']))[0]
            N=12
        else:
            obs=archive[f'arr_{j}']
            N=len(data[0][j])
        tr,te=base.split(obs,j)
        R,r=b.fit(N,tr,True,depth_sd=.02)
        np.testing.assert_allclose(r,cache[f'r{j}'],atol=1e-6)
        part=np.zeros(N,int)
        for k,idx in enumerate(base.components(N,tr)[1]):part[idx]=k
        c,t=te[:,:2].astype(int).T
        n=np.bincount(t)
        start=np.cumsum(n)-n
        keep=np.bincount(t,weights=(part[c]!=part[c[start[t]]]))==0
        assert np.array_equal(keep,cache[f'x{j}'][:,11]>0)
        out[str(j)]=np.c_[te,b.world(R,c,te[:,2:]),r*b.forward(R)[c],part[c],keep[t]]
    np.savez_compressed(f'rays{m}.npz',**out)
    print('prepared',m,flush=True)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):prepare(m)
