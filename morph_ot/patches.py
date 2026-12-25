"""Build pairwise multiscale terrain descriptor costs. Run from morph_ot/."""
import sys,numpy as np,torch
from torch.nn import functional as F
def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def lights():
    a=np.deg2rad(np.arange(0,360,45))
    return gpu([[np.sin(t)*np.cos(h),np.cos(t)*np.cos(h),np.sin(h)] for h in np.deg2rad([8,28]) for t in a])
def pool(x):
    return F.avg_pool2d(x,20,20).flatten(2)
def descriptor(im,mask):
    # im has one channel per solar direction.
    area=pool(mask)
    mean=lambda x:pool(x*mask)/area.clamp_min(.01)
    features=[]
    for k in [3,7,13]:
        v=F.avg_pool2d(im,k,1,k//2,count_include_pad=False)
        dx=v.roll(-1,3)-v.roll(1,3)
        dy=v.roll(-1,2)-v.roll(1,2)
        lap=v.roll(1,2)+v.roll(-1,2)+v.roll(-1,3)+v.roll(1,3)-4*v
        power=dx.square()+dy.square()
        p=mean(power)
        scale=(p*area).sum(2,keepdim=True)/area.sum(2,keepdim=True).clamp_min(.1)
        den=p+.15*scale+1.
        # Relative roughness, curvature energy and axial structure tensor.
        geom=torch.stack([torch.log((p+1)/(scale+1)).clamp(-3,3)*.35,
           mean(lap.abs())*k**.5/den.sqrt(),mean(dx.square()-dy.square())/den,mean(2*dx*dy)/den],-1)
        signed=torch.stack([mean(dx)/den.sqrt(),mean(dy)/den.sqrt(),mean(lap)*k**.5/den.sqrt()],-1)
        features.extend([geom,signed])
    return features
def compute(im,ok,norm,mirror):
    lights3=lights()
    n=norm/127
    if mirror:n=n.flip(2)
    depth=(n.square().sum(-1)>.5).float()[:,None]
    ground=depth*(ok[:,None].float())
    # Keep the derivative centers away from the sky. Inpainted fiducial centers excluded.
    inside=1-F.max_pool2d(1-depth,13,1,6)
    row=torch.arange(80,device=im.device)[None,None,:,None]
    start=torch.where(ok[:,None]>0,row,80).amin(2,keepdim=True)
    mask=ground*inside*(row>=start+5)
    mask[:,:,:2]=0;mask[:,:,-2:]=0;mask[:,:,:,:2]=0;mask[:,:,:,-2:]=0
    area=pool(mask)[:,0]
    mass=torch.where(area>.12,area,0.)
    mass=mass/mass.sum(1,keepdim=True).clamp_min(.01)
    ref=19+215*(n@lights3.T).permute(0,3,1,2).clamp_min(0)**.61
    desc=descriptor(torch.cat([im[:,None],ref],1),mask)
    costs=[]
    for v in desc:
        a=v[:,:1];b=v[:,1:]
        costs.append(((a[:,:,:,None]-b[:,:,None]).square().sum(-1)).clamp_max(6))
    return torch.stack(costs,-1),mass

@torch.no_grad()
def build(m,mirror=False):
    q=np.load(f'query{m}.npz')
    F0,S=q['P'].shape[:2]
    im,ok=gpu(q['im']),gpu(q['ok'])
    A=[];W=[]
    for j in range(S):
        n=torch.as_tensor(np.load(f'n{m}_{j}.npy'),device='cuda')
        a=[];w=[]
        for i in range(0,F0,48):
            ix=slice(i,i+48)
            v,t=compute(im[ix],ok[ix],n[ix].float(),mirror)
            a.append(v.half());w.append(t)
        A.append(torch.cat(a));W.append(torch.cat(w))
    a=torch.stack(A,1)
    w=torch.stack(W,1)*gpu(q['valid'])[:,None,None]
    assert torch.isfinite(a).all()
    return a,w
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        a,w=build(m)
        torch.save((a.cpu(),w.cpu()),f'cost{m}.pt')
        print(m,a.shape,float((w.sum(-1)>0).float().mean()),flush=True)
