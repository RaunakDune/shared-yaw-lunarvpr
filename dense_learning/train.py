"""Dense ray correspondence and differentiable first-return rendering."""
import torch,sys,json,numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
train=[0,2,4,6]
modes=['match','geometry','render']
def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def unit(x):return F.normalize(x,dim=-1)
def rotation(p):
    y,h,r=torch.deg2rad(p).unbind(-1)
    a,b=y.sin(),y.cos()
    c,d=h.sin(),h.cos()
    u,v=r.sin(),r.cos()
    return torch.stack([b*v-a*c*u,-b*u-a*c*v,a*d,d*u,d*v,c,-a*v-b*c*u,a*u-b*c*v,b*d],-1).reshape(-1,3,3)
def rays(p,f):
    u=torch.arange(16,device=p.device)*32-240
    x=u.repeat(16)
    y=-u.repeat_interleave(16)
    return torch.stack([x/f[:,None],y/f[:,None],torch.ones_like(x/f[:,None])],2)@rotation(p).transpose(1,2)
def project(r,p,f):
    v=r@rotation(p)
    return v[:,:,:2]*gpu([1,-1])/v[:,:,2:].clamp_min(.01)*f/256

def load(m):
    t=np.load(f'target{m}.npz')
    X=gpu(np.load(f'patch{m}.npy'))
    T=gpu(t['T']).flatten(1,2)
    pose=gpu(t['pose'])
    light=gpu(t['light'])
    r=rays(pose,torch.full_like(pose[:,0],256/np.tan(np.deg2rad(24.5))))
    # World ENU to tangent, radial and up at each bearing.
    a=torch.atan2(r[:,:,0],r[:,:,2])
    for v in (T[:,:,2:],):
        e,n=v[:,:,0].clone(),v[:,:,1].clone()
        v[:,:,0]=e*a.cos()-n*a.sin()
        v[:,:,1]=e*a.sin()+n*a.cos()
    e,n=light[:,0,None],light[:,1,None]
    L=torch.stack([e*a.cos()-n*a.sin(),e*a.sin()+n*a.cos(),light[:,2,None].expand_as(a)],2)
    return X,T,pose,L

class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,96),nn.GELU())
        self.desc=nn.Linear(96,48)
        self.geom=nn.Linear(96,35)
        with torch.no_grad():self.geom.bias[:32].fill_(-3)
    def forward(self,x):
        h=self.enc(x)
        u=self.geom(h)
        alpha=u[:,:,:32].sigmoid()
        through=(1-alpha).cumprod(-1)
        w=alpha*F.pad(through[:,:,:-1],(1,0),value=1.)
        return unit(self.desc(h)),w,unit(u[:,:,32:]+gpu([0,0,1]))

def render(w,n,L):
    opacity=w.sum(-1)
    distance=(w*torch.linspace(0,1,32,device=w.device)).sum(-1)/opacity.clamp_min(1e-6)
    radiance=(18+210*(n*L).sum(-1).clamp_min(.0001)**.72)/255
    return opacity,distance,opacity*radiance

def losses(net,x,t,pose,L,mode):
    z,w,n=net(x)
    N=len(z)//2
    f=256/np.tan(np.deg2rad(24.5))
    r=rays(pose,torch.full_like(pose[:,0],f))
    grid=project(r,pose.roll(N,0),f)
    xy=((grid+1)*8).long().clamp(0,15)
    target=xy[:,:,1]*16+xy[:,:,0]
    # A positive must hit terrain in both cameras at a compatible range.
    v,d=t[:,:,:2].unbind(2)
    ok=(grid.abs().amax(-1)<1)&(v>.5)&(v.roll(N,0).gather(1,target)>.5)
    ok&=(d-d.roll(N,0).gather(1,target)).abs()<.045
    sim=z@z.roll(N,0).transpose(1,2)/.08
    # Cross-station distractors prevent a purely within-view position code.
    other=z.roll(1,0)[:,::4]
    logits=torch.cat([sim,z@other.transpose(1,2)/.08],2)
    match=F.cross_entropy(logits[ok],target[ok])
    opacity,depth,image=render(w,n,L)
    den=v.sum().clamp_min(1)
    def avg(err):return (err*v).sum()/den
    vis=F.binary_cross_entropy(opacity.clamp(.00001,.99999),v)
    deptherr=avg((depth-d).abs())
    normal=avg(1-(t[:,:,2:]*n).sum(-1))
    # Differentiable compositing with known sun and a relighting control.
    photo=0.
    for sun in (L,L*gpu([-1,-1,1])):
        ideal=v*(18+210*(t[:,:,2:]*sun).sum(-1).clamp_min(0)**.72)/255
        photo=photo+.5*(render(w,n,sun)[2]-ideal).abs().mean()
    loss=match
    if mode!='match':loss=loss+vis+3*deptherr+10*normal
    if mode=='render':loss=loss+4*photo
    metrics=torch.stack([match,deptherr,normal,photo,vis,ok.float().mean()])
    return loss,metrics.detach()

def fit():
    data=[load(m) for m in train]
    X,T,P,L=[torch.cat([a[i][:len(a[1])] for a in data]) for i in range(4)]
    logs={}
    for mode in modes:
        torch.manual_seed(730)
        net=Field().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        g=torch.Generator(device='cuda').manual_seed(314)
        logs[mode]=[]
        for epoch in range(12):
            rows=[]
            for ix in torch.randperm(len(X)//4,device='cuda',generator=g).split(48):
                a=torch.randint(4,ix.shape,device='cuda',generator=g)
                b=(a+torch.randint(1,4,ix.shape,device='cuda',generator=g))%4
                ids=torch.cat([4*ix+a,4*ix+b])
                loss,v=losses(net,X[ids],T[ids],P[ids],L[ids],mode)
                opt.zero_grad()
                loss.backward()
                opt.step()
                rows.append(v)
            row=torch.stack(rows).mean(0).tolist()
            logs[mode].append(row)
            if epoch in (0,11):print(mode,epoch,row,flush=True)
        torch.save(net.state_dict(),mode+'.pt')
    Path('training.json').write_text(json.dumps(logs,indent=2))
if __name__=='__main__':fit()
