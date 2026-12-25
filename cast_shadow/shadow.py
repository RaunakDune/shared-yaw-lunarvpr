"""Visibility and gradient evidence. One GPU, run from cast_shadow/."""
import torch,sys,hashlib,numpy as np
from torch.nn import functional as F
def gpu(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def fetch(g,xy,step):
    z=xy*gpu([1,-1])/(step*(g.shape[-1]//2))
    return F.grid_sample(g[None],z.reshape(1,-1,1,2),padding_mode='border',align_corners=True)[0,:,:,0].T.reshape(*xy.shape[:-1],len(g))
def field(z,step):
    h=gpu(z)
    dy,dx=torch.gradient(h,spacing=step)
    return torch.stack([h,-dx,dy])
def rays(xy,z,step,far,R):
    # Coordinates in the observer's tangent frame. Upward solar rays curve away from the sphere.
    d=xy.norm(dim=-1)
    p=fetch(z,xy,step)
    if far is not None:p=torch.where((d<=800)[...,None],p,fetch(far,xy,50))
    n=F.normalize(torch.cat([p[...,1:]+xy/R,torch.ones_like(p[...,:1])],-1),dim=-1)
    az=torch.arange(12,device='cuda')*np.pi/6
    direction=torch.stack([az.sin(),az.cos()],1)
    els=gpu([8.,28.])*np.pi/180
    sun=torch.cat([direction[None]*els.cos()[:,None,None],els.sin()[:,None,None].expand(-1,12,1)],2)
    local=(n@sun.reshape(-1,3).T).clamp_min(0)**.61
    horizon=[]
    for origin,g,h in [(False,z,step)] if far is None else [(True,z,step),(False,far,50)]:
        use=(d>0) if far is None else ((d>0)&(d<=800) if origin else d>800)
        out=torch.full((*d.shape,12),-1.,device='cuda')
        ids=torch.where(use.flatten())[0]
        distances=gpu(np.geomspace(h,6000,40))
        for idx in ids.split(4096):
            if not len(idx):continue
            o=xy.reshape(-1,2)[idx]
            target=o[:,None,None,:]+direction[None,:,None,:]*distances[None,None,:,None]
            H=fetch(g[:1],target,h)[...,0]
            if origin:
                H=torch.where(target.norm(dim=-1)<=800,H,fetch(far[:1],target,50)[...,0])
            tangent=(H-p[...,0].flatten()[idx,None,None])/distances-(distances/2+(o@direction.T)[:,:,None])/R
            limit=(far.shape[-1]//2*50 if far is not None else g.shape[-1]//2*h)
            out.view(-1,12)[idx]=tangent.masked_fill(target.abs().amax(-1)>limit,-1).amax(-1)
        horizon.append(out)
    slope=horizon[0] if len(horizon)==1 else torch.maximum(*horizon)
    vis=(slope[...,None,:]<els.tan()[:,None]).flatten(-2).float()
    return local.permute(0,3,1,2),vis.permute(0,3,1,2),(d>0).float()[:,None]
def blur(x):return F.avg_pool2d(x,3,1,1)
def grad(x):
    x=blur(x)
    return x.roll(-1,3)-x.roll(1,3),x.roll(-1,2)-x.roll(1,2)
def query(m):
    q=np.load(f'../morph_ot/query{m}.npz')
    x=gpu(q['im'])[:,None]/255
    ok=gpu(q['ok'])[:,None]
    ok=ok*(gpu(q['valid'])[:,None,None,None])
    f=gpu(np.load(f'../marginal/input{m}.npz')['f']) if m>=15 else torch.full_like(x[:,0,0,0],256/np.tan(np.deg2rad(24.5)))
    v=gpu((np.arange(80)+.5)*512/80-256)
    y,u=torch.meshgrid(-v,v,indexing='ij')
    ray=torch.stack([u.expand(len(x),-1,-1),y.expand(len(x),-1,-1),f[:,None,None].expand(-1,80,80)],3)
    features=[]
    for a,h in [(0,0),(.75,0),(-.75,0),(0,.75),(0,-.75)]:
        a,h=np.deg2rad([a,h]);s,t=np.sin(a),np.cos(a);b,c=np.sin(h),np.cos(h)
        new=ray@gpu([[t,0,-s],[-s*b,c,-t*b],[s*c,b,t*c]])
        grid=new[...,:2]*gpu([1,-1])*(f[:,None,None,None]/256)/new[...,2:]
        im,mask=F.grid_sample(torch.cat([x,ok],1),grid,align_corners=False).split(1,1)
        mask=(mask>.999).float()
        mask=1-F.max_pool2d(1-mask,3,1,1)
        mask[:,:,:3]=0;mask[:,:,-3:]=0;mask[:,:,:,:3]=0;mask[:,:,:,-3:]=0
        dx,dy=grad(im)
        norm=(dx**2+dy**2+.025**2).sqrt()
        features.append((dx/norm,dy/norm,mask))
    return q,features

def compare(photo,local,vis,land):
    # Separate attached shading and changes in direct solar visibility.
    support=1-F.max_pool2d(1-land,7,1,3)
    a,b=grad(local)
    c,d=grad(vis)
    # Strong response only where the surface would receive direct light.
    shade=blur(local)
    c=c*shade;d=d*shade
    e,f=grad(local*(.14+.86*vis))
    ref=[]
    for x,y in [(a,b),(c,d),(e,f),(c.roll(9,3),d.roll(9,3))]:
        norm=(x*x+y*y+.03**2).sqrt()
        ref.append((x/norm,y/norm,(x*x+y*y).sqrt()/norm))
    out=[]
    for X,Y,mask in photo:
        W=mask*support
        scores=[]
        for x,y,n in ref:
            dot=X*x+Y*y
            den=(W*n).sum((2,3))+12
            scores.extend([(dot*W).sum((2,3))/den,(dot.abs()*W).sum((2,3))/den])
        out.append(torch.stack(scores,2))
    return torch.stack(out,2),((photo[0][2]*support*ref[1][2]).sum((2,3)))
@torch.no_grad()
def run(m):
    q,photo=query(m);all_scores=[];counts=[];coverage=[]
    for j in range(q['P'].shape[1]):
        g=np.load(f'grid{m}_{j}.npz')
        xy=gpu(g['xy']);step=int(g['s']);coverage.append(float(g['frac']))
        z=field(g['z'],step);far=field(g['far'],50) if m>=15 else None
        parts=[];ns=[]
        for lo in range(0,len(xy),24):
            sl=slice(lo,lo+24)
            p=[tuple(t[sl] for t in row) for row in photo]
            local,vis,land=rays(xy[sl],z,step,far,float(g['R']))
            s,n=compare(p,local,vis,land)
            parts.append(s.cpu().numpy().astype('f2'));ns.append(n.cpu().numpy().astype('f2'))
        all_scores.append(np.concatenate(parts));counts.append(np.concatenate(ns))
    x=np.stack(all_scores,1);n=np.stack(counts,1)
    assert np.isfinite(x).all()
    np.savez_compressed(f'features{m}.npz',scores=x,count=n,coverage=coverage,step=step,
         valid=q['valid'],P=q['P'],pixels=q['pixels'])
    print(m,x.shape,float(n.mean()),min(coverage),flush=True)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):run(m)
