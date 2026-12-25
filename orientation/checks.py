"""Analytic limiting cases of the GPU scorer. No benchmark data required."""
from orient import *
import common
x=gpu(np.broadcast_to(np.linspace(-.3,.3,80),(1,1,80,80)).copy())
one=torch.ones_like(x)
N=unit(torch.cat([x,0*x,one],1))
S=unit(gpu([[1.,0.,1.],[-1.,0.,1.],[0.,1.,1.],[1.,0.,1.],[1.,0.,1.]])).unsqueeze(0)
for k in [3,7]:
    def score(im,n=N,mask=one):return compare(im,mask,n,one,S,k)[0]
    a=score(x)
    b=score(-x)
    c=score(x.transpose(2,3))
    assert a[0]>0 and c[0]<0 and a[1]>0 and a[2]<0
    torch.testing.assert_close(a[0],b[0])
    torch.testing.assert_close(a[1],-b[1])
    torch.testing.assert_close(a[1],a[4])
    assert not score(x,mask=0*one).any()
    flat=score(x,torch.cat([0*x,0*x,one],1))
    print(flat)
    clean=common.compare(x,one,torch.cat([0*x,0*x,one],1),one,S,k)
    assert clean.abs().max()<1e-5
    assert flat[:6].abs().max()<1e-5
    assert score(one).abs().max()<1e-5
    print(k,'rank-one axis, reversal, orthogonal gradient, mask and flat limits passed')
