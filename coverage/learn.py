"""Train pooled descriptors and predict visible correct matches."""
import sys,csv
sys.path[:0]=['../metric_reprojection']
from metric import *
from solve import groups
off=np.array([[0,0],[20,0],[-20,0],[0,20],[0,-20]])
def bank(m):
    d=np.load(f'surface{m}.npz')
    old=np.load(f'../range_learning/surface{m}.npz')
    np.testing.assert_allclose(d['depth'][:,0],old['depth'],atol=1e-4)
    R=gpu(d['depth'].reshape(-1,256))
    G=gpu(np.load(f'X{m}.npy')).view(-1,2,256,384)
    S=len(G)//120
    X=gpu(np.load(f'../range_learning/X{m}.npy')[S*48:] if m<15 else np.load(root/f'patch{m}.npy')[S*48:])
    p=gpu([[15*(i%24),-10,0] for i in range(len(G))])
    ray=rays(p,torch.full_like(p[:,0],f0))
    M=ray*(R/ray[:,:,[0,2]].norm(dim=2))[:,:,None]
    E=gpu(d['eye'])
    C=gpu(off)[:,[0,0,1]].repeat(S,1)
    C[:,1]=(E-E[:,:1]).flatten()
    return X,G,M,R,C,old
def labels(data):
    X,G,M,R,C,d=data
    f=torch.arange(len(X),device='cuda').repeat_interleave(5)
    b=f//24*5+torch.arange(len(f),device='cuda')%5
    p=gpu(d['pose']).reshape(-1,3)[f]
    j=b*24+(p[:,0]/15).round().long()%24
    c=gpu(d['center']).reshape(-1,3)[f]-C[b]
    u,z=project(M[j],c,p,torch.full_like(p[:,0],f0))
    r=(M[j]-c[:,None])[:,:,[0,2]].norm(dim=2)
    D=gpu(d['range']).reshape(-1,1,224,224)[f]
    seen=F.grid_sample(D,u[:,:,None]/256,mode='nearest',align_corners=False)[:,0,:,0]
    valid=(R[j]>4)&(z>1)&(u.abs().amax(-1)<240)&(seen>0)&((r-seen).abs()<.12*r+1)
    k=((u+256)/32).long().clamp(0,15)
    return f,j,R[j],valid,16*k[:,:,1]+k[:,:,0]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,96),nn.GELU(),nn.Linear(96,48))
        self.vis=nn.Sequential(nn.Linear(99,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x):return unit(self.enc(x))
    def visible(self,a,b,r,sim):
        top,k=sim.max(2)
        dst=b.gather(1,k[:,:,None].expand(-1,-1,48))
        features=torch.cat([a,dst,torch.stack([r.log1p()/10,top,sim.logsumexp(2)-top],2)],2)
        return self.vis(features.detach()).squeeze(2)

def fit():
    torch.manual_seed(4117)
    data=[]
    for m in [0,1,3,5]:
        d=bank(m)
        f,j,r,v,k=labels(d)
        data.append((d[0][f],d[1][j],r,v,k))
    X,G,R,V,K=map(torch.cat,zip(*data))
    net=Net().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006)
    hist=[]
    for epoch in range(16):
        losslog=[]
        for i in torch.randperm(len(X),device='cuda').split(48):
            a,b=net(G[i]),net(X[i])
            sim=((a@b[:,None].transpose(2,3)).amax(1)/.065)
            v=V[i];k=K[i];r=R[i]
            if not v.any():continue
            good=v&(sim.topk(8,2).indices==k[:,:,None]).any(2)
            vis=net.visible(unit(a.mean(1)),b,r,sim)
            mask=(r>4)&(r<100)
            loss=F.cross_entropy(sim[v],k[v])
            if mask.any():loss=loss+F.binary_cross_entropy_with_logits(vis[mask],good[mask].float())
            opt.zero_grad();loss.backward();opt.step()
            losslog.append(float(loss.detach()))
        hist.append(float(np.mean(losslog)))
        print(epoch,hist[-1])
    torch.save(net.state_dict(),'model.pt')
    Path('training.json').write_text(json.dumps(dict(pairs=int(V.sum()),near=int((V&(R<100)).sum()),loss=hist),indent=2))
if __name__=='__main__':fit()
