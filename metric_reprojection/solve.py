"""Joint probabilistic correspondence and continuous pose inference."""
from metric import *
def groups(m):
    if m<8:return np.arange(144).reshape(12,12)
    folder=Path('../dem_pose' if m==15 and Path('../dem_pose').exists() else '../TerrainPose' if m==15 else f'../apollo{m}')
    lab=np.load(folder/('labels.npz' if m==15 else 'validation.npz'))
    out=[]
    for j in np.unique(lab['pan']):
        ix=np.where(lab['pan']==j)[0]
        out.append(ix[np.argsort(lab['frame'][ix])])
    return out

@torch.no_grad()
def associations(m,name,oracle=False):
    G,M,R,X=data(m)
    net=loadnet(name).eval()
    d=np.load(f'../marginal/input{m}.npz')
    P=gpu(d['P'])
    if oracle:
        ref=np.load(f'../dense/pset{m}.npz')['truth'].reshape(144,9)
        P[...,1:]=gpu(ref[:,:3])[:,None,None]
        P[...,0]=1
    f=gpu(d['f'])
    assert len(X)==len(P)
    def enc(x):return torch.cat([net(a)[0] for a in x.split(128)])
    q=enc(X)
    g=enc(G.flatten(0,1)).view(len(G),2,256,-1)
    S=P.shape[1]
    p=P.reshape(-1,4)
    i=torch.arange(len(p),device='cuda')
    frame=i//(S*3)
    j=(i//3%S)*24+(p[:,1]/15).round().long()%24
    # Staggered sampling at all 16 rows.
    ix=torch.arange(64,device='cuda')*4+torch.arange(64,device='cuda')//4%4
    M,R=M[:,ix],R[:,ix]
    results=[]
    for b in i.split(320):
        src=g[j[b]][:,:,ix]
        sim=(src@q[frame[b],None].transpose(2,3)).amax(1)
        logits=sim/.065
        logp=logits.log_softmax(2)
        val,selected=logp.topk(8,dim=-1)
        results.append((pixels()[selected],val.exp()))
    uv,w=map(torch.cat,zip(*results))
    gid=np.full(len(P),-1)
    for a,ids in enumerate(groups(m)):gid[ids]=a
    assert gid.min()>=0
    link=torch.tensor(gid,device='cuda')[frame]*S+i//3%S
    return P,f[frame],M[j],R[j],link,uv,w

def solve(inputs,motion,shuffle=False,penalty=.12,known=False):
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
        density=(w*torch.exp(-.5*sq/(20**2))).sum(-1)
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

def run(m):
    out={}
    for name in ['prior','translated']:
        z=associations(m,name)
        def add(key,result):
            v,c,a=result
            assert np.isfinite(v).all() and np.isfinite(c).all() and np.isfinite(a).all()
            out[key]=v;out[key+'_c']=c;out[key+'_p']=a
        base,joint=solve(z,True)
        add(name,joint)
        if name=='translated':
            add('fixed',base)
            add('rotate',solve(z,False)[1])
            add('shuffle',solve(z,True,True)[1])
            add('weak',solve(z,True,penalty=.012)[1])
            add('weakshuffle',solve(z,True,True,penalty=.012)[1])
        del z
    if m<8:
        z=associations(m,'translated',oracle=True)
        add('oracle',solve(z,True,known=True)[1])
        add('oracle_weak',solve(z,True,penalty=.012,known=True)[1])
    out['groups']=np.concatenate(groups(m))
    np.savez_compressed(f'pose{m}.npz',**out)
    print(m,out['translated'].shape,np.median(np.linalg.norm(out['translated_c'],axis=-1)),flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):run(m)
