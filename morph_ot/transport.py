"""Learn nonnegative ground cost weights on simulated groups. GPU 1."""
from patches import *
import json,math
from pathlib import Path
eps=.12
def kl(x,y):
    return x*((x+1e-25).log()-(y+1e-25).log())-x+y

def objective(C,w,mode,steps):
    # Reference measure a x a on common visible patch support.
    a=w[:,:,None,:]
    ref=a[...,None]*a[...,None,:]
    balanced=mode=='balanced'
    rho=.3
    exponent=1 if balanced else rho/(eps+rho)
    with torch.no_grad():
        K=(-C/eps).exp()
        v=torch.ones_like(a)
        for _ in range(steps):
            u=(K@(a*v).unsqueeze(-1)).squeeze(-1).clamp_min(1e-18).pow(-exponent)
            v=(K.transpose(-1,-2)@(a*u).unsqueeze(-1)).squeeze(-1).clamp_min(1e-18).pow(-exponent)
        plan=ref*u[...,None]*K*v[...,None,:]
        penalty=eps*kl(plan,ref).sum((-2,-1))
        if not balanced:penalty+=rho*(kl(plan.sum(-1),a)+kl(plan.sum(-2),a)).sum(-1)
    # Envelope gradient of minimized regularized cost.
    return (plan*C).sum((-2,-1))+penalty

def logits(a,w,weights,mode='full',steps=20):
    xy=gpu([[x,y] for y in range(4) for x in range(4)])/3
    spatial=.4*torch.cdist(xy,xy).square()
    if mode=='unordered':spatial=spatial*0
    cost=(a.float()@weights)
    if mode=='aligned':z=(cost.diagonal(dim1=-2,dim2=-1)*w[:,:,None]).sum(-1)
    else:
        k=60 if mode=='balanced' else steps
        z=objective(cost+spatial,w,mode,k)-objective(spatial[None,None,None],w,mode,k)
    # Center among supported stations. Missing evidence is neutral.
    ok=(w.sum(-1)>0).float()[:,:,None]
    return ((z*ok).sum(1,keepdim=True)/ok.sum(1,keepdim=True).clamp_min(1)-z)*ok

def load(m):
    return torch.load(f'cost{m}.pt',weights_only=True,map_location='cuda')
def learn():
    torch.manual_seed(9162)
    a,w=map(torch.cat,zip(load(0),load(2)))
    sun=np.concatenate([np.load(f'../semantic/scene{m}.npz')['sun'].transpose(1,0,2).reshape(-1,2) for m in [0,2]])
    target=torch.tensor((np.rint(sun[:,0]/45).astype(int)%8+8*(sun[:,1]>18)).astype('int64'),device='cuda')
    v=torch.zeros(6,device='cuda',requires_grad=True)
    opt=torch.optim.Adam([v],lr=.09)
    history=[]
    for epoch in range(8):
        rows=[]
        for ids in torch.randperm(len(target),device='cuda').split(6):
            ix=(12*ids[:,None]+torch.arange(12,device='cuda')).flatten()
            weights=v.softmax(0)
            t=logits(a[ix],w[ix],weights).view(-1,12,12,16).sum(1)*20/math.sqrt(12)
            y=ids%12
            station=F.cross_entropy(t.logsumexp(2),y)
            light=F.cross_entropy(t[torch.arange(len(y)),y],target[ids])
            loss=station+.25*light+.02*v.square().sum()
            opt.zero_grad();loss.backward();opt.step()
            rows.append([station.item(),light.item()])
        history.append([np.mean(rows,0).tolist(),v.softmax(0).detach().tolist()])
        print(epoch,history[-1],flush=True)
    Path('learned.json').write_text(json.dumps(dict(weights=history[-1][1],history=history),indent=2))

@torch.no_grad()
def run(m,training):
    a,w=load(m) if training else build(m)
    out={}
    p=gpu(json.load(open('learned.json'))['weights'])
    if m==4:
        t=logits(a[:12],w[:12],p)
        print('step check',float((t-logits(a[:12],w[:12],p,steps=60)).abs().max()))
    for mode in ['full','aligned','balanced','unordered','axial','fine','uniform','coarse','signed','mirror']:
        weights=p.clone()
        if mode=='mirror':
            del a,w
            a,w=build(m,True)
        if mode=='axial':weights[1::2]=0
        if mode=='signed':weights[::2]=0
        if mode=='fine':weights[2:]=0
        if mode=='coarse':weights[:4]=0
        if mode=='uniform':weights.fill_(1.)
        weights/=weights.sum()
        out[mode]=torch.cat([logits(x,y,weights,mode) for x,y in zip(a.split(96),w.split(96))]).cpu().numpy()
    q=np.load(f'query{m}.npz')
    out.update(P=q['P'],valid=q['valid'],pixels=q['pixels'])
    assert all(np.isfinite(x).all() for k,x in out.items() if k!='pixels')
    np.savez_compressed(f'costs{m}.npz',**out)
    print('done',m,out['full'].shape,flush=True)
if __name__=='__main__':
    trainmode=sys.argv[1]=='fit'
    if trainmode:learn()
    for m in [4,6] if trainmode else [1,3,5,7,15,16,17]:run(m,trainmode)
