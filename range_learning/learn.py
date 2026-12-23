"""Range-sensitive matching on independent near-field reconstructions."""
import sys
sys.path.insert(0,'../metric_reprojection')
from metric import *
ntrain=[0,1,3,5,7,9]
ntest=[2,4,6,8,10,11]
def gallery(m):
    d=np.load(f'surface{m}.npz')
    rho=gpu(d['depth']).reshape(-1,256)
    pose=gpu([[15*(i%24),-10,0] for i in range(len(rho))])
    ray=rays(pose,torch.full_like(pose[:,0],f0))
    xyz=ray*(rho/ray[:,:,[0,2]].norm(dim=-1))[:,:,None]
    X=gpu(np.load(f'X{m}.npy'))
    G=X[:2*len(pose)].reshape(-1,2,256,384)
    return G,xyz,rho,X[2*len(pose):],d

def matched(m):
    G,M,R,X,d=gallery(m)
    P=gpu(d['pose']).reshape(-1,3)
    C=gpu(d['center']).reshape(-1,3)
    D=gpu(d['range']).reshape(-1,1,224,224)
    j=torch.arange(len(P),device='cuda')//24*24+(P[:,0]/15).round().long()%24
    U,z=project(M[j],C,P,torch.full_like(P[:,0],f0))
    seen=F.grid_sample(D,U[:,:,None]/256,mode='nearest',align_corners=False)[:,0,:,0]
    camera=(M[j]-C[:,None])@rotation(P)
    r=(M[j]-C[:,None])[:,:,[0,2]].norm(dim=2)
    valid=(R[j]>4)&(z>1)&(U.abs().amax(-1)<240)&(seen>0)&((r-seen).abs()<.12*r+1)
    q=D[:,0,7::14,7::14].flatten(1)
    return X,G[j],M[j],R[j],P,C,U,valid,r,q

def jacobian(camera,rot):
    x,y,z=camera.unbind(2)
    z=z.clamp_min(1)
    o=torch.ones_like(x);v=o*0
    A=torch.stack([o,v,-x/z,v,-o,y/z],2).reshape(*x.shape,2,3)*(f0/z[:,:,None,None])
    skew=torch.stack([v,-z,y,z,v,-x,-y,x,v],2).reshape(*x.shape,3,3)
    # Columns: east and north, height, three local rotations. Prior scales 10 m, 2 m, 2 deg.
    J=torch.cat([-A@rot.transpose(1,2)[:,None,:,[0,2,1]],A@skew],-1)
    return J*gpu([10,10,2,.0349066,.0349066,.0349066])/32

def information(J,prob):
    a=J.flatten(1,2).double()
    H=torch.eye(6,device=J.device,dtype=torch.double)+a.transpose(1,2)@(a*prob.repeat_interleave(2,dim=1).double()[:,:,None])
    return (torch.linalg.slogdet(H)[1]-torch.linalg.slogdet(H[:,2:,2:])[1]).float()

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=Field()
        self.features.load_state_dict(torch.load('../metric_reprojection/translated.pt',weights_only=True))
        self.shift=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Linear(64,2),nn.Tanh())
        self.depth=nn.Linear(96,1)
    def forward(self,x):
        h=self.features.enc(x)
        return unit(self.features.desc(h)),self.depth(h).squeeze(-1).sigmoid()

def init(name):
    model=Model().cuda()
    if name!='previous':model.load_state_dict(torch.load(name+'.pt',weights_only=True))
    return model

def fit():
    X,G,M,R,P,C,U,V,r,q=map(torch.cat,zip(*(matched(m) for m in ntrain)))
    print('training',len(X),int(V.sum()),int(((r<100)&V).sum()))
    J=jacobian((M-C[:,None])@rotation(P),rotation(P))
    J[~V]=0
    target=((U+256)/32).long().clamp(0,15)
    target=target[:,:,1]*16+target[:,:,0]
    logs={}
    for mode in ['equal','range','info']:
        torch.manual_seed(19331)
        net=Model().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.01)
        logs[mode]=[]
        for epoch in range(14):
            rows=[]
            for ix in torch.randperm(len(X),device='cuda').split(24):
                light=torch.randint(2,(len(ix),),device='cuda')
                z,dist=net(torch.cat([X[ix],G[ix,light]]))
                b,a=z.chunk(2)
                logits=a@b.transpose(1,2)/.065
                v=V[ix];t=target[ix]
                chosen=b.gather(1,t[:,:,None].expand(-1,-1,48))
                off=16*net.shift(torch.cat([a,chosen],-1))
                err=(pixels()[t]+off-U[ix]).norm(dim=2)
                ce=F.cross_entropy(logits[v],t[v],reduction='none')
                weight=torch.ones_like(ce)
                if mode!='equal':
                    weight=1+3/(1+(r[ix][v]/100)**2)
                match=((ce+.25*err[v]/16)*weight).sum()/weight.sum()
                # Explicit per-ray horizontal range reconstruction, sky excluded.
                gt=torch.cat([q[ix],R[ix]])
                mask=(gt>0)&(gt<=800)
                depth=F.smooth_l1_loss(dist[mask],torch.log1p(gt[mask])/np.log(801),beta=.08)
                probability=logits.softmax(2).gather(2,t[:,:,None]).squeeze(2)
                quality=probability*torch.exp(-.5*(err/16)**2)
                info=information(J[ix],quality).mean()
                loss=match+depth-(.3*info if mode=='info' else 0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                opt.step()
                rows.append(torch.stack([loss,match,depth,info]).detach())
            row=torch.stack(rows).mean(0).tolist()
            assert np.isfinite(row).all()
            logs[mode].append(row)
            if epoch in [0,13]:print(mode,epoch,row,flush=True)
        torch.save(net.state_dict(),mode+'.pt')
    Path('training.json').write_text(json.dumps(logs,indent=2))
if __name__=='__main__':fit()
