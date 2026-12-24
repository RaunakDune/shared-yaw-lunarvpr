"""Distant pose mixture followed by near-field position inference."""
from experts import *
def inputs(m,local):
    if local or m>=15:
        with cwd('../range_learning'):G,M,R,X,d=gallery(m)
        if not local:X=gpu(np.load(root/f'patch{m}.npy')[len(G)*2:])
    else:G,M,R,X=data(m)
    if local:
        rng=np.random.default_rng(19021+m)
        a=d['pose'].reshape(-1,3)
        P=gpu(np.c_[np.ones(len(X)),a+rng.normal(0,[3,2,2],a.shape)])[:,None,None]
        f=torch.full_like(P[:,0,0,0],f0)
        group=np.arange(len(X)).reshape(-1,12)
    else:
        d=np.load(f'../marginal/input{m}.npz')
        P,f=gpu(d['P']),gpu(d['f'])
        group=groups(m)
    assert len(P)==len(X)
    gid=np.full(len(X),-1);half=gid.copy()
    for j,ids in enumerate(group):
        gid[ids]=j
        half[ids]=np.arange(len(ids))%2
    assert gid.min()>=0
    S,K=P.shape[1:3]
    i=torch.arange(P.numel()//4,device='cuda')
    frame=i//(S*K)
    station=frame//24 if local else i//K%S
    j=station*24+(P.reshape(-1,4)[:,1]/15).round().long()%24
    link=torch.tensor(gid,device='cuda')[frame]*S+i//K%S
    ix=torch.arange(64,device='cuda')*4+torch.arange(64,device='cuda')//4%4
    args=(P,f[frame],M[:,ix][j],R[:,ix][j],link,gpu(half)[frame])
    return args,(G[:, :,ix],X,frame,j),np.concatenate(group)

@torch.no_grad()
def matches(inp,name):
    G,X,frame,j=inp
    model=loadnet(name)
    q=model(X);g=model(G)
    results=[]
    for b in torch.arange(len(j),device='cuda').split(192):
        src=g[j[b]];dst=q[frame[b]]
        logp=((src@dst[:,None].transpose(2,3)).amax(1)/.065).log_softmax(2)
        v,k=logp.topk(8,dim=-1)
        y=dst[torch.arange(len(k),device='cuda')[:,None,None],k]
        dx=model.offset(unit(src.mean(1))[:,:,None].expand_as(y),y)
        results.append((pixels()[k]+dx,v.exp()))
    return tuple(map(torch.cat,zip(*results)))

def residual(uv,w,x,z,mask,var):
    r2=(x[:,:,None]-uv).square().sum(-1)
    g=w*torch.exp(-.5*r2/var)*(400/var)
    density=g.sum(-1)*mask*(z>1)
    return torch.log1p(density/.015).sum(1)/64,density

def far_stage(args,corr):
    P,f,M,R,link,half=args
    p=P.reshape(-1,4)
    ok=(P[...,0].amax((1,2))>0).float()
    a=torch.zeros_like(p[:,1:],requires_grad=True)
    opt=torch.optim.Adam([a],lr=.1)
    scale=gpu([2,1.5,2])
    def score():
        pose=p[:,1:]+a*scale
        x,z=project(M,torch.zeros_like(pose),pose,f)
        value,mass=residual(*corr,x,z,R>=100,400.)
        return value-.025*a.square().sum(1),pose,mass
    for _ in range(15):
        v,_,_=score()
        opt.zero_grad()
        (-v.sum()).backward()
        opt.step()
    with torch.no_grad():
        v,pose,mass=score()
        v=v.view(*P.shape[:3])
        # Scalar Laplace approximation in tangent space with a two-degree prior.
        # Normalization represents overlapping patches as correlated samples.
        support=(mass/(mass+.015)).sum(1)/8
        sd2=1/(1/np.deg2rad(2)**2+support*(f/20)**2)
        mix=(2*P[...,0]+2*v).softmax(2)*ok[:,None,None]
        return v,pose,mix.flatten(),sd2

def near_stage(args,corr,far,hard=False,split=True):
    P,f,M,R,link,half=args
    v,pose,mix,sd2=far
    var=400+(f.square()*sd2)[:,None,None]
    if hard:
        mix=F.one_hot(mix.view(*v.shape).argmax(2),v.shape[2]).float()
        mix=(mix*(P[...,0].amax((1,2))>0)[:,None,None]).flatten()
        var=400.
    n=int(link.max())+1
    scale=gpu([30,4,30])
    mask=(R>4)&(R<100)
    def predict(c):
        x,z=project(M,c[link]*scale,pose,f)
        return residual(*corr,x,z,mask,var)[0]
    def accumulate(value):
        return torch.zeros(n,device='cuda').index_add_(0,link,mix*value)
    def optimize(use):
        c=torch.zeros((n,3),device='cuda',requires_grad=True)
        opt=torch.optim.Adam([c],lr=.09)
        for _ in range(20):
            u=predict(c)
            cost=.012*c.square().sum()-(mix*use*u).sum()
            opt.zero_grad()
            cost.backward()
            opt.step()
        return c.detach()
    c=optimize(1.)
    value=predict(c)
    base=predict(torch.zeros_like(c))
    reliability=torch.zeros(n,device='cuda')
    if split:
        c1=optimize(1-half)
        c2=optimize(half)
        a=accumulate((predict(c1)-base)*half)
        b=accumulate((predict(c2)-base)*(1-half))
        reliability=torch.minimum(a,b)
    return value.view(*v.shape),c.view(-1,v.shape[1],3)*scale,reliability.view(-1,v.shape[1])

@torch.no_grad()
def recall(m):
    with cwd('../range_learning'):X,G,M,R,P,C,U,V,r,q=matched(m)
    k=((U+256)/32).long()
    target=16*k[:,:,1]+k[:,:,0]
    rows=[]
    for name in ['near','far','joint']:
        model=loadnet(name)
        a,b=model(G),model(X)
        best=(a@b[:,None].transpose(2,3)).amax(1).topk(8,dim=2).indices
        right=best==target[:,:,None]
        for label,mask in [('near',R<100),('far',R>=100)]:
            use=V&mask
            rows.append([m,name,label,int(use.sum()),int(right[:,:,0][use].sum()),int(right.any(2)[use].sum())])
    return rows

def run(m,local):
    args,inp,order=inputs(m,local)
    out={'order':order}
    for name in ['dual','joint']:
        distant=matches(inp,'far' if name=='dual' else name)
        far=far_stage(args,distant)
        out[name+'_far']=far[0]
        out[name+'_angles']=far[1].view(*far[0].shape,3)
        out[name+'_sd']=far[3].sqrt()
        close=matches(inp,'near') if name=='dual' else distant
        value,c,r=near_stage(args,close,far)
        out[name]=value;out[name+'_c']=c;out[name+'_r']=r
        if name=='dual':
            out['hard'],out['hard_c'],_=near_stage(args,close,far,True,False)
            out['shuffle'],out['shuffle_c'],_=near_stage(args,tuple(t.roll(17,1) for t in close),far,False,False)
        del close,distant
    out={k:t.cpu().numpy() if torch.is_tensor(t) else t for k,t in out.items()}
    if local:
        out['truth']=np.load(f'../range_learning/surface{m}.npz')['center'].reshape(-1,12,3)[:,0]
    assert all(np.isfinite(t).all() for t in out.values())
    tag='local' if local else 'pose'
    np.savez_compressed(f'{tag}{m}.npz',**out)
    print(tag,m,out['dual'].shape,flush=True)

if __name__=='__main__':
    testmode=sys.argv[1]=='test'
    for m in ntest if testmode else cal_local:run(m,True)
    for m in [1,3,5,7,15,16,17] if testmode else train:run(m,False)
    if testmode:
        with open('recall.csv','w',newline='') as file:
            w=csv.writer(file);w.writerow(['region','expert','range','points','one','eight'])
            for m in ntest:w.writerows(recall(m))
