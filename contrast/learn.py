"""Frozen DINOv2 patches, matched simulation-only training. Run in contrast/."""
import torch,sys,json,hashlib
from torch import nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path
dev='cuda'
train=[0,2,4,6]
def unit(x):return F.normalize(x,dim=-1)

class Head(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.embed=nn.Sequential(nn.Linear(384,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64))
        if mode=='netvlad':
            self.assign=nn.Linear(64,16)
            self.centers=nn.Parameter(torch.randn(16,64)*.08)
        else:
            self.depth=nn.Linear(64,1)
            self.proj=nn.Linear(64*8,256)
    def forward(self,x):
        z=self.embed(x.flatten(1,2))
        if self.mode=='netvlad':
            z=unit(z)
            a=self.assign(z).softmax(-1)
            v=a.transpose(1,2)@z-a.sum(1)[:,:,None]*self.centers
            return unit(unit(v).flatten(1)),None
        depth=self.depth(z).view(-1,4,8)
        # Preserve horizontal order, aggregate rows using a depth-gradient gate.
        logits=depth if self.mode=='terrain' else depth*0
        w=(logits*2).softmax(1)
        v=(z.view(-1,4,8,64)*w[...,None]).sum(1)
        return unit(self.proj(unit(v).flatten(1))),depth

def tensor(x):return torch.as_tensor(x,device=dev,dtype=torch.float32)
def arrays(m):
    d=np.load(f'tokens{m}.npz')
    return tensor(d['patch']),tensor(d['cls']),tensor(d['T'])

def fit():
    log={}
    data=[arrays(m) for m in train]
    X=torch.cat([x[:len(t)] for x,_,t in data]).reshape(-1,4,4,8,384)
    T=torch.cat([t for _,_,t in data]).reshape(-1,4,4,8)
    assert len(X)==1152
    for mode in ['netvlad','plain','terrain']:
        torch.manual_seed(3901)
        net=Head(mode).to(dev)
        optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        generator=torch.Generator(device=dev).manual_seed(382)
        log[mode]=[]
        for epoch in range(24):
            losses=[]
            for ids in torch.randperm(len(X),generator=generator,device=dev).split(96):
                # Distinct variants. Two views of the same station-heading cell.
                a=torch.randint(4,(len(ids),),device=dev,generator=generator)
                b=(a+torch.randint(1,4,(len(ids),),device=dev,generator=generator))%4
                i=torch.cat([ids,ids]);k=torch.cat([a,b])
                z,d=net(X[i,k])
                q,r=z.chunk(2)
                sim=q@r.T/.07
                # Nearby headings at the same station are ambiguous negatives.
                diff=(ids[:,None]-ids[None,:]).abs()
                sim=sim.masked_fill(((diff==1)|(diff==23))&((ids[:,None]//24)==(ids[None,:]//24)),-1e4)
                y=torch.arange(len(ids),device=dev)
                loss=(F.cross_entropy(sim,y)+F.cross_entropy(sim.T,y))/2
                if mode=='terrain':loss=loss+2*F.smooth_l1_loss(d,T[i,k],beta=.1)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            log[mode].append(torch.stack(losses).mean().item())
        print(mode,log[mode][0],log[mode][-1])
        torch.save(net.state_dict(),mode+'.pt')
    Path('train.json').write_text(json.dumps(log,indent=2))

@torch.no_grad()
def score(m):
    X,cls,T=arrays(m)
    n=len(T)
    variants=4 if m in train else 2
    sky=np.load(f'../marginal/input{m}.npz')['P']
    assert len(X)-n==len(sky) and n==sky.shape[1]*24*variants
    result={}
    def compare(name,z):
        sim=z[n:]@z[:n].T
        result[name]=sim.reshape(len(sky),-1,24,variants)[:,:,:,:2].cpu().numpy()
    compare('dino',unit(cls))
    compare('mean',unit(X.mean((1,2))))
    for name in ['plain','terrain','netvlad']:
        head=Head(name).to(dev)
        head.load_state_dict(torch.load(name+'.pt',weights_only=True))
        compare(name,head.eval()(X)[0])
    np.savez_compressed(f'sim{m}.npz',**result)
    print(m,n,len(sky))

if __name__=='__main__':
    if sys.argv[1]=='train':fit()
    for m in map(int,sys.argv[2:]):score(m)
