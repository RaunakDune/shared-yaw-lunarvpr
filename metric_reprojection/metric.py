"""Metric, visibility-filtered reprojection. Run from metric_reprojection/."""
import sys
sys.path.insert(0,'../dense_learning')
from train import gpu,rotation,rays,unit,Field,train,nn,F,np,torch,Path,json
root=Path('../dense_learning')
f0=256/np.tan(np.deg2rad(24.5))
def pixels():
    u=torch.arange(16,device='cuda')*32.-240
    return torch.stack([u.repeat(16),u.repeat_interleave(16)],-1)
def project(points,center,pose,f):
    camera=(points-center[:,None])@rotation(pose)
    return camera[:,:,:2]*gpu([1,-1])*f[:,None,None]/camera[:,:,2:].clamp_min(.5),camera[:,:,2]

def data(m):
    raw=np.load(root/f'target{m}.npz')
    x=gpu(np.load(root/f'patch{m}.npy'))
    n=len(raw['pose'])
    v=4 if m in train else 2
    views=x[:n].reshape(-1,v,256,384)[:,:2]
    pose=gpu(raw['pose'][::v])
    t=gpu(raw['T'][::v]).flatten(1,2)
    ray=rays(pose,torch.full_like(pose[:,0],f0))
    rho=torch.expm1(t[:,:,1]*11)
    xyz=ray*(rho/ray[:,:,[0,2]].norm(dim=-1))[:,:,None]
    return views,xyz,rho,x[n:]

def pairs(m):
    g,xyz,rho,_=data(m)
    a=np.load(f'train{m}.npz')
    x=gpu(np.load(f'X{m}.npy'))
    C,P,D=map(gpu,[a['C'],a['P'],a['D']])
    j=torch.arange(len(C),device='cuda')//48*24+(P[:,0]/15).round().long()%24
    world=xyz[j]
    uv,z=project(world,C,P,torch.full_like(P[:,0],f0))
    seen=F.grid_sample(D[:,None],uv[:,:,None]/256,mode='nearest',align_corners=False)[:,0,:,0]
    dist=(world-C[:,None])[:,:,[0,2]].norm(dim=-1)
    valid=(z>1)&(rho[j]>3)&(uv.abs().amax(-1)<240)&(seen>0)&((dist-seen).abs()<.12*dist+1.)
    return x,g[j],uv,valid,world,C,P

def loadnet(name):
    net=Field().cuda()
    path=root/'render.pt' if name=='prior' else Path(name+'.pt')
    net.load_state_dict(torch.load(path,weights_only=True))
    return net

def fit():
    torch.manual_seed(420)
    X,G,U,V,M,C,P=map(torch.cat,zip(*(pairs(m) for m in train)))
    net=loadnet('prior')
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.01)
    log=[]
    for epoch in range(10):
        stats=[]
        for ids in torch.randperm(len(X),device='cuda').split(36):
            light=torch.randint(2,(len(ids),),device='cuda')
            v=V[ids]
            q,k=net(torch.cat([X[ids],G[ids,light]]))[0].chunk(2)
            # A gallery point predicts a distribution over query image coordinates.
            logits=(k@q.transpose(1,2))[v]/.065
            truth=U[ids][v]
            target=((truth+256)/32).long()
            ce=F.cross_entropy(logits,target[:,0]+16*target[:,1])
            # Robust subpixel reprojection residual on the posterior mean.
            estimated=logits.softmax(1)@pixels()
            err=(estimated-truth).norm(dim=-1)
            loss=ce+.35*torch.log1p((err/20)**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            stats.append(torch.stack([loss.detach(),ce.detach(),err.detach().median(),v.float().mean()]))
        row=torch.stack(stats).mean(0).tolist()
        print(epoch,row,flush=True)
        log.append(row)
    torch.save(net.state_dict(),'translated.pt')
    Path('log.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':fit()
