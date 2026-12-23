"""Numerical checks on a training block. Run on Joshi."""
from learn import *
X,G,M,R,P,C,U,V,r,q=matched(0)
a,b=torch.where(V)
a,b=a[:60],b[:60]
rot=rotation(P[a])
points=M[a,b][:,None]
cam=(points-C[a,None])@rot
J=jacobian(cam,rot)
def perturb(d):
    center=C[a].double()+d[[0,2,1]]*gpu([10,2,10])
    x,y,z=d[3:]*.0349066
    o=x*0
    skew=torch.stack([o,-z,y,z,o,-x,-y,x,o]).view(3,3)
    v=(points.double()-center[:,None])@rot.double()@torch.matrix_exp(skew)
    return v[:,:,:2]*gpu([1,-1])*f0/(32*v[:,:,2:])
autograd=torch.autograd.functional.jacobian(perturb,torch.zeros(6,device='cuda',dtype=torch.double),vectorize=True)
print('Maximum Jacobian difference',float((J-autograd).abs().max()))
torch.testing.assert_close(J.double(),autograd,rtol=2e-4,atol=2e-5)
p=torch.rand(len(J),1,device='cuda',requires_grad=True)
I=information(J,p)
H=torch.eye(6,device='cuda',dtype=torch.double)+(J[:,0].double().transpose(1,2)@J[:,0].double())*p.double()[:,:,None]
S=H[:,:2,:2]-H[:,:2,2:]@torch.linalg.solve(H[:,2:,2:],H[:,2:,:2])
torch.testing.assert_close(I,torch.linalg.slogdet(S)[1].float())
I.sum().backward()
assert p.grad.min()>-1e-5 and torch.isfinite(p.grad).all()
print('Schur complement and monotonicity checks passed.')
for m in ntrain:
    X,G,M,R,P,C,U,V,r,q=matched(m)
    assert torch.isfinite(X).all()
    print('Training region, visible and near pairs',m,int(V.sum()),int((V&(r<100)).sum()))
