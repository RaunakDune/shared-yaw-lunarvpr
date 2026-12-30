"""Numerical and ideal-observation checks. Run on the original server."""
from solve import *
torch.manual_seed(4321)
p=torch.randn(6,3,device='cuda')*gpu([120,8,6])
f=torch.full_like(p[:,0],f0)
r=rays(p,f)
world=r*(torch.rand(6,256,1,device='cuda')*650+100)
center=gpu([12,1,-7]).expand(6,3)
uv,z=project(world,center,p,f)
a,_=project(world,center*0,p,f)
err=(a-pixels()).abs().max()
print('Identity projection maximum pixel error',err.item())
assert err<.001
def check(c,q):
    return project(world[:2,:6].double(),c,q,f[:2].double())[0]
assert torch.autograd.gradcheck(check,(center[:2].clone().double().requires_grad_(),p[:2].double().requires_grad_()))
print('Pose derivative check passed')
P=torch.cat([torch.ones_like(p[:,:1]),p],1).view(2,1,3,4)
data=P,f,world,z,torch.zeros(6,dtype=torch.long,device='cuda'),uv[:,:,None],torch.ones_like(z[:,:,None])
for known in [True,False]:
    base,fit=solve(data,True,penalty=.012,known=known)
    e=np.linalg.norm(fit[1][0,0]-center[0].cpu().numpy())
    print('Exact correspondences, fixed angles',known,'center error after 20 steps (m)',e)
    assert e<np.linalg.norm(center[0].cpu().numpy())
for m in train:
    X,G,U,V,M,C,P=pairs(m)
    f=torch.full_like(P[:,0],f0)
    static,_=project(M,torch.zeros_like(C),P,f)
    disparity=(U-static).norm(dim=-1)
    print('region, valid pairs, median shift (px), share over 32 px',m,int(V.sum()),disparity[V].median().item(),(disparity[V]>32).float().mean().item())
