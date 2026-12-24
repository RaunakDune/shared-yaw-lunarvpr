"""Reconstruct previous diagnostic with noisy heading selection."""
from learn import *
for m in [2,4,6,8,10,11]:
    data=bank(m)
    d=data[-1]
    p=d['pose'].reshape(-1,3)
    a=p+np.random.default_rng(19021+m).normal(0,[3,2,2],p.shape)
    # Build rays in exact camera pose, replace only reference heading index.
    X,G,M,R,C,old=data
    i=torch.arange(len(X),device='cuda')
    j=i//24*120+(gpu(a)[:,0]/15).round().long()%24
    c=gpu(d['center']).reshape(-1,3)
    u,z=project(M[j],c,gpu(p),torch.full_like(c[:,0],f0))
    r=(M[j]-c[:,None])[:,:,[0,2]].norm(dim=2)
    D=gpu(d['range']).reshape(-1,1,224,224)
    seen=F.grid_sample(D,u[:,:,None]/256,mode='nearest',align_corners=False)[:,0,:,0]
    h=torch.arange(256,device='cuda')
    ok=(h%4==h//16%4)&(R[j]>4)&(R[j]<100)&(z>1)&(u.abs().amax(-1)<240)&(seen>0)&((r-seen).abs()<.12*r+1)
    print(m,*ok.reshape(8,-1).sum(1).tolist())
