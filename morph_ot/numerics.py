"""Post-freeze numerical checks on a calibration batch. Run on the original server."""
from transport import *
a,w=load(4)
x=a[:12].float();w=w[:12]
p=gpu(json.load(open('learned.json'))['weights'])
xy=gpu([[i,j] for j in range(4) for i in range(4)])/3
C=(x@p+.4*torch.cdist(xy,xy).square()).double().requires_grad_()
w=w.double()
for mode,steps in [('full',20),('balanced',60)]:
    cost=objective(C,w,mode,steps)
    plan=torch.autograd.grad(cost.sum(),C)[0]
    mass=w[:,:,None]
    if mode=='balanced':
        print('balanced max row L1 discrepancy',float((plan.sum(-1)-mass).abs().sum(-1).max()))
        print('balanced max col L1 discrepancy',float((plan.sum(-2)-mass).abs().sum(-1).max()))
    else:
        print('mean transported mass',float(plan.sum((-2,-1))[w.sum(2)>0].mean()))
        u=torch.cos(C.detach()*7)
        with torch.no_grad():
            eps0=1e-5
            fd=(objective(C+u*eps0,w,mode,steps)-objective(C-u*eps0,w,mode,steps))/(2*eps0)
            print('envelope directional error',float((fd-(plan*u).sum((-2,-1))).abs().max()))
    with torch.no_grad():
        print(mode,'cost discrepancy vs 180 steps',float((cost-objective(C,w,mode,180)).abs().max()))
