from metric import *
def solve(inputs,motion,shuffle=False,penalty=.12,known=False,logrange=None):
    P,f,M,R,link,uv,w=inputs
    if shuffle:
        uv=uv.roll(17,1)
        w=w.roll(17,1)
    p=P.reshape(-1,4)
    S=P.shape[1]
    N=int(link.max().item())+1
    active=(P[...,0].amax((1,2))>0).float()
    weights=(2*P[...,0]).softmax(2)*active[:,None,None]
    angle=torch.zeros((len(p),3),device='cuda',requires_grad=True)
    center=torch.zeros((N,3),device='cuda',requires_grad=True)
    solver=torch.optim.Adam([angle,center],lr=.12)
    scale=gpu([30,4,30])
    a_scale=gpu([2,1.5,2])
    def compute():
        C=center*scale if motion else center*0.
        A=p[:,1:]+angle*a_scale*(0 if known else 1)
        x,z=project(M,C[link],A,f)
        sq=((x[:,:,None]-uv)**2).sum(-1)
        # Soft correspondence mixture with a constant outlier component.
        pair=w
        if logrange is not None:
            horizontal=(M-C[link,None])[:,:,[0,2]].norm(dim=-1)
            discrepancy=(torch.log1p(horizontal)[:,:,None]-logrange)/.65
            gate=(R<100)[:,:,None]
            pair=w*torch.where(gate,.2+.8/(1+discrepancy.square()),1.)
        density=(pair*torch.exp(-.5*sq/(20**2))).sum(-1)
        ok=(R>4)&(z>1)
        value=(torch.log1p(density/.015)*ok).sum(1)/64
        value=value-.018*(angle**2).sum(-1)
        return value.view(*P.shape[:3]),C,A
    def record():
        with torch.no_grad():
            v,C,A=compute()
            return v.cpu().numpy(),C.view(-1,S,3).cpu().numpy(),A.view(*P.shape[:3],3).cpu().numpy()
    base=record()
    for _ in range(20):
        v,C,A=compute()
        cost=-(weights*v).sum()+penalty*(center**2).sum()
        solver.zero_grad()
        cost.backward()
        solver.step()
    return base,record()
