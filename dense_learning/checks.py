"""Check subpixel reprojection, gradients and front-to-back mass on the original server."""
from train import *
torch.manual_seed(507)
p=torch.randn(8,3,device='cuda')*gpu([120,10,5])
f=torch.full_like(p[:,0],565.)
r=rays(p,f)
xy=project(r,p,565.)
idx=torch.arange(16,device='cuda')*2/16-15/16
grid=torch.stack([idx.repeat(16),idx.repeat_interleave(16)],1)
err=(xy-grid[None]).abs().max()
assert err<1e-5
for name in ['geometry','render']:
    net=Field().cuda()
    net.load_state_dict(torch.load(name+'.pt',weights_only=True))
    X=gpu(np.load('patch0.npy',mmap_mode='r')[:8].copy())
    z,w,n=net(X)
    assert torch.all(w>=0) and torch.all(w.sum(-1)<1.00001)
    src=unit(torch.randn_like(n)+gpu([0.,0.,1.]))
    o,d,i=render(w,n,src)
    i.mean().backward()
    grad=net.geom.weight.grad
    assert grad.isfinite().all() and grad[:32].norm()>0 and grad[32:].norm()>0
    print(name,'projection error',err.item(),'opacity and normal gradients',grad[:32].norm().item(),grad[32:].norm().item())
torch.manual_seed(507)
a=torch.randn(2,2,32,dtype=torch.float64)
b=torch.rand(2,2,3,dtype=torch.float64)
def process(a,b):
    x=a.sigmoid()
    w=x*F.pad((1-x).cumprod(-1)[:,:,:-1],(1,0),value=1)
    return render(w,unit(b),torch.ones_like(b)/np.sqrt(3))
print('finite differences',torch.autograd.gradcheck(process,(a.requires_grad_(),b.requires_grad_())))
