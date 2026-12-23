"""Frozen patch matching, joint pose solver and independent controls."""
from learn import *
from solve import groups
from solver import solve
import csv
heads=['previous','equal','range','info']

@torch.no_grad()
def associate(m,name,local=False,original=False):
    if original or (not local and m<8):G,M,R,X=data(m)
    else:
        G,M,R,X,d=gallery(m)
        if not local:
            X=gpu(np.load(root/f'patch{m}.npy')[len(G)*2:])
    if local:
        # Local solver diagnostic only. Known site and perturbed initial attitude.
        rng=np.random.default_rng(19021+m)
        orient=d['pose'].reshape(-1,3)
        P=gpu(np.c_[np.ones(len(X)),orient+rng.normal(0,[3,2,2],orient.shape)])[:,None,None]
        f=torch.full_like(P[:,0,0,0],f0)
        gid=np.arange(len(X))//12
    else:
        d=np.load(f'../marginal/input{m}.npz')
        P,f=gpu(d['P']),gpu(d['f'])
        gid=np.full(len(X),-1)
        for a,ids in enumerate(groups(m)):gid[ids]=a
    assert gid.min()>=0 and len(X)==len(P)
    model=init(name).eval()
    q,depth=model(X)
    g=model(G.flatten(0,1))[0].view(len(G),2,256,48)
    S=P.shape[1];K=P.shape[2]
    p=P.reshape(-1,4)
    i=torch.arange(len(p),device='cuda')
    frame=i//(S*K)
    s=frame//24 if local else i//K%S
    j=s*24+(p[:,1]/15).round().long()%24
    ix=torch.arange(64,device='cuda')*4+torch.arange(64,device='cuda')//4%4
    results=[]
    for b in i.split(192):
        src=g[j[b]][:,:,ix]
        dst=q[frame[b]]
        sim=(src@dst[:,None].transpose(2,3)).amax(1)
        val,sel=(sim/.065).log_softmax(-1).topk(8,dim=-1)
        uv=pixels()[sel]
        shift=torch.zeros_like(uv)
        if name!='previous':
            v=dst[torch.arange(len(b),device='cuda')[:,None,None],sel]
            shift=16*model.shift(torch.cat([unit(src.mean(1))[:,:,None].expand_as(v),v],-1))
        results.append((uv,shift,val.exp(),depth[frame[b,None,None],sel]*np.log(801)))
    uv,shift,w,logrange=map(torch.cat,zip(*results))
    link=torch.tensor(gid,device='cuda')[frame]*S+i//K%S
    return (P,f[frame],M[:,ix][j],R[:,ix][j],link,uv+shift,w),shift,logrange

@torch.no_grad()
def diagnostic(m):
    X,G,M,R,P,C,U,V,r,q=matched(m)
    rows=[]
    for name in heads:
        model=init(name).eval()
        dst,depth=model(X)
        src=model(G.flatten(0,1))[0].view(len(X),2,256,48)
        sim=(src@dst[:,None].transpose(2,3)).amax(1)
        idx=sim.topk(8,dim=2).indices
        xy=((U+256)/32).long()
        target=xy[:,:,1]*16+xy[:,:,0]
        correct=target[:,:,None]==idx
        near=(q>0)&(q<100)
        pred=torch.expm1(depth*np.log(801))
        for band,cond in enumerate([r<100,r>=100]):
            ok=V&cond
            rows.append(dict(region=m,head=name,band=band,count=int(ok.sum()),one=int(correct[:,:,0][ok].sum()),
              eight=int(correct.any(2)[ok].sum()),rays=int(near.sum()),
              absolute=float((q-pred).abs()[near].sum()) if name!='previous' else ''))
    return rows

def run(m,local):
    out={}
    def add(key,z,penalty=.012,shuffle=False,depth=None):
        first,(v,c,a)=solve(z,True,penalty=penalty,shuffle=shuffle,logrange=depth)
        out[key]=v
        out[key+'_c']=c
        if key=='info':out['fixed']=first[0]
    for head in heads:
        z,shift,logrange=associate(m,head,local)
        add(head,z)
        if head=='info':
            add('reconstruct',z,depth=logrange)
            add('strong',z,.12)
            add('shuffle',z,shuffle=True)
            add('cell',(*z[:5],z[5]-shift,z[6]))
            add('distant',(*z[:3],z[3]*(z[3]>=100),*z[4:]))
    if local:
        out['truth']=np.load(f'surface{m}.npz')['center'].reshape(-1,12,3)[:,0]
        with open(f'control{m}.csv','w',newline='') as file:
            rows=diagnostic(m)
            writer=csv.DictWriter(file,fieldnames=rows[0])
            writer.writeheader();writer.writerows(rows)
    else:
        out['groups']=np.concatenate(groups(m))
        if m>=15:
            add('regional',associate(m,'info',False,True)[0])
            out['coverage']=np.load(f'surface{m}.npz')['coverage']
    assert all(np.isfinite(t).all() for t in out.values())
    prefix='local' if local else 'pose'
    np.savez_compressed(f'{prefix}{m}.npz',**out)
    print(prefix,m,out['info'].shape,flush=True)

if __name__=='__main__':
    held=sys.argv[1]=='test'
    for m in ntest if held else ntrain:run(m,True)
    for m in [1,3,5,7,15,16,17] if held else train:run(m,False)
